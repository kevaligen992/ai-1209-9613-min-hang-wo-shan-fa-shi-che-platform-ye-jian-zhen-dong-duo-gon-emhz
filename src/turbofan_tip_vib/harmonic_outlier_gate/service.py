from __future__ import annotations

import math
from typing import Sequence

from turbofan_tip_vib.flutter_shard_sum.contracts import ShardAccumulator
from turbofan_tip_vib.hangar_wal_store.contracts import CalibrationVersion, LedgerSnapshot
from turbofan_tip_vib.harmonic_outlier_gate.contracts import (
    GateAdmissionResult,
    HarmonicWeightReport,
    RoundRiskReport,
    StaleVersionGateError,
    StationGateDecision,
)
from turbofan_tip_vib.rotor_grad_accum.contracts import OptimizerStepResult


class HarmonicOutlierGateService:
    """Computes overflow-safe harmonic risk weights, damps burst outliers, and blocks stale commits."""

    def __init__(self) -> None:
        self._last_active_digest: str | None = None
        self._damped_history: dict[str, int] = {}

    def sync_ledger_version(self, snapshot: LedgerSnapshot) -> bool:
        if self._last_active_digest != snapshot.active_digest:
            self._last_active_digest = snapshot.active_digest
            self._damped_history.clear()
            return True
        return False

    def damped_station_counts(self, config_digest: str) -> dict[str, int]:
        if config_digest != self._last_active_digest:
            return {}
        return dict(self._damped_history)

    def compute_harmonic_risk_weights(
        self,
        station_ids: Sequence[str],
        harmonic_logits: Sequence[float],
        active_masks: Sequence[bool],
    ) -> HarmonicWeightReport:
        """Compute normalized risk weights and log-partition across stations with extreme-logit safety."""
        if not (len(station_ids) == len(harmonic_logits) == len(active_masks)):
            raise ValueError("station_ids, harmonic_logits, and active_masks must have equal length")

        finite_logits = [
            float(val)
            for val, mask in zip(harmonic_logits, active_masks)
            if mask and math.isfinite(val)
        ]
        if not finite_logits:
            zeros = tuple(0.0 for _ in station_ids)
            return HarmonicWeightReport(
                station_ids=tuple(station_ids),
                probabilities=zeros,
                log_partition=0.0,
                max_logit=0.0,
                all_masked=True,
            )

        peak = max(finite_logits)
        shifted_exps: list[float] = []
        exp_sum = 0.0
        for val, mask in zip(harmonic_logits, active_masks):
            if not mask or not math.isfinite(val):
                shifted_exps.append(0.0)
                continue
            diff = float(val) - peak
            term = math.exp(diff) if diff > -745.0 else 0.0
            shifted_exps.append(term)
            exp_sum += term

        if exp_sum <= 0.0 or not math.isfinite(exp_sum):
            zeros = tuple(0.0 for _ in station_ids)
            return HarmonicWeightReport(
                station_ids=tuple(station_ids),
                probabilities=zeros,
                log_partition=peak,
                max_logit=peak,
                all_masked=True,
            )

        probs = tuple(term / exp_sum for term in shifted_exps)
        log_part = peak + math.log(exp_sum)
        return HarmonicWeightReport(
            station_ids=tuple(station_ids),
            probabilities=probs,
            log_partition=log_part,
            max_logit=peak,
            all_masked=False,
        )

    def evaluate_admission(
        self,
        shard: ShardAccumulator,
        step_result: OptimizerStepResult,
        calibration: CalibrationVersion,
        ledger_snapshot: LedgerSnapshot,
        frame_seqs: Sequence[int],
        retracted_seqs: set[int] | None = None,
    ) -> GateAdmissionResult:
        self.sync_ledger_version(ledger_snapshot)
        retracted = retracted_seqs or set()

        if (
            shard.calibration_rev != ledger_snapshot.active_version
            or shard.config_digest != ledger_snapshot.active_digest
            or step_result.config_digest != ledger_snapshot.active_digest
            or calibration.config_digest != ledger_snapshot.active_digest
        ):
            raise StaleVersionGateError(
                f"stale update rejected: shard={shard.calibration_rev}/{shard.config_digest}, "
                f"ledger={ledger_snapshot.active_version}/{ledger_snapshot.active_digest}"
            )

        quarantined_reasons: list[str] = []
        for seq in frame_seqs:
            if seq in retracted:
                quarantined_reasons.append(f"retracted_frame:{seq}")

        for val in step_result.updated_weights:
            if not math.isfinite(val):
                quarantined_reasons.append("non_finite_weight")
                break

        means = shard.feature_means()
        clearance_mean_z = means[1]
        amp_mean_z = means[2]
        harmonic_mean_z = means[3]

        station_names = tuple(sorted(shard.station_counts.keys()))
        if station_names:
            logits = [
                harmonic_mean_z * 2.0 + 0.5 * amp_mean_z - 0.1 * clearance_mean_z
                for _ in station_names
            ]
            masks = [True for _ in station_names]
            weight_report = self.compute_harmonic_risk_weights(station_names, logits, masks)
        else:
            weight_report = HarmonicWeightReport(
                station_ids=(),
                probabilities=(),
                log_partition=0.0,
                max_logit=0.0,
                all_masked=True,
            )

        decisions: list[StationGateDecision] = []
        damped_stations: list[str] = []
        burst_hit = (
            abs(harmonic_mean_z) > calibration.burst_z_threshold
            or abs(amp_mean_z) > calibration.burst_z_threshold
        )

        for st_id, prob in zip(weight_report.station_ids, weight_report.probabilities):
            if burst_hit:
                damped_stations.append(st_id)
                self._damped_history[st_id] = self._damped_history.get(st_id, 0) + 1
                decisions.append(
                    StationGateDecision(
                        station_id=st_id,
                        harmonic_z=harmonic_mean_z,
                        amp_z=amp_mean_z,
                        risk_weight=prob * calibration.burst_damping_factor,
                        damped=True,
                        quarantined=False,
                        reason="harmonic_burst_damped",
                    )
                )
            else:
                decisions.append(
                    StationGateDecision(
                        station_id=st_id,
                        harmonic_z=harmonic_mean_z,
                        amp_z=amp_mean_z,
                        risk_weight=prob,
                        damped=False,
                        quarantined=False,
                        reason="nominal",
                    )
                )

        admitted = len(quarantined_reasons) == 0
        return GateAdmissionResult(
            admitted=admitted,
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            damped_stations=tuple(damped_stations),
            quarantined_reasons=tuple(quarantined_reasons),
            harmonic_log_partition=weight_report.log_partition,
            station_decisions=tuple(decisions),
        )

    def assess_round_risk(
        self,
        shard: ShardAccumulator,
        calibration: CalibrationVersion,
        covered_stations: Sequence[str],
        expected_stations: Sequence[str],
    ) -> RoundRiskReport:
        """Adjudicate the in-round flutter verdict from accumulated same-round statistics.

        The verdict stays provisional while any expected station has not yet reported,
        because late stations shift the round means and can flip the determination.
        """
        means = shard.feature_means()
        clearance_mean_z = means[1]
        amp_mean_z = means[2]
        harmonic_mean_z = means[3]
        risk_logit = 2.0 * harmonic_mean_z + 0.5 * amp_mean_z - 0.1 * clearance_mean_z
        burst_hit = (
            abs(harmonic_mean_z) > calibration.burst_z_threshold
            or abs(amp_mean_z) > calibration.burst_z_threshold
        )
        covered = tuple(sorted({str(s) for s in covered_stations}))
        missing = tuple(sorted(set(expected_stations) - set(covered)))
        provisional = bool(missing) or shard.active_count <= 0
        return RoundRiskReport(
            verdict="flutter_risk" if burst_hit else "nominal",
            provisional=provisional,
            burst_detected=burst_hit,
            risk_logit=float(risk_logit),
            clearance_mean_z=float(clearance_mean_z),
            amp_mean_z=float(amp_mean_z),
            harmonic_mean_z=float(harmonic_mean_z),
            burst_z_threshold=float(calibration.burst_z_threshold),
            covered_stations=covered,
            missing_stations=missing,
        )
