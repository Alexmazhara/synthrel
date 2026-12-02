"""
Temporal dependency resolver and validator.
Supports all relational operators (>=, >, <=, <), inhomogeneous Poisson timelines
with diurnal profiles and pause windows, and A/B date shuffling.
"""
from typing import List, Optional, Tuple
import numpy as np

from synthrel.core.models import TemporalDependencyConfig
from synthrel.generators.distributions import DistributionSampler


class TemporalEngine:
    """
    Computes dependent timestamps ensuring chronological validity.
    """

    def __init__(self, sampler: DistributionSampler):
        self.sampler = sampler

    def generate_timeline(
        self,
        start_time_iso: str,
        end_time_iso: str,
        size: int,
        distribution: str = "uniform",
        peak_hour: int = 20,
        amplitude: float = 0.75,
        pause_windows: Optional[List[List[str]]] = None,
    ) -> np.ndarray:
        """
        Generates base timestamps sorted chronologically.
        Supports 'uniform' and 'poisson_timeline' (inhomogeneous Poisson process
        with diurnal cosine intensity profile and optional pause windows).
        """
        start = int(np.datetime64(start_time_iso, "s").astype("int64"))
        end = int(np.datetime64(end_time_iso, "s").astype("int64"))
        if end <= start:
            raise ValueError(f"end_time ({end_time_iso}) must be after start_time ({start_time_iso})")

        if distribution == "poisson_timeline":
            seconds = self._sample_inhomogeneous_poisson(
                start_sec=start,
                end_sec=end,
                size=size,
                peak_hour=peak_hour,
                amplitude=amplitude,
            )
        else:
            seconds = self.sampler.rng.integers(start, end, size=size, dtype=np.int64)

        if pause_windows:
            seconds = self._exclude_pause_windows(seconds, start, end, pause_windows)

        seconds.sort()
        return seconds.astype("datetime64[s]")

    def _sample_inhomogeneous_poisson(
        self,
        start_sec: int,
        end_sec: int,
        size: int,
        peak_hour: int = 20,
        amplitude: float = 0.75,
    ) -> np.ndarray:
        """
        Vectorized inhomogeneous Poisson timeline with diurnal intensity:
        lambda(h) = 1 + amplitude * cos(2 * pi * (h - peak_hour) / 24)
        Produces evening peak around `peak_hour` and night trough 12h away.
        """
        hours = np.arange(24, dtype=np.float64)
        intensities = 1.0 + amplitude * np.cos(2.0 * np.pi * (hours - peak_hour) / 24.0)
        intensities = np.clip(intensities, 0.05, None)
        hour_probs = intensities / intensities.sum()

        total_days = max(1, (end_sec - start_sec) // 86400)
        start_day_base = (start_sec // 86400) * 86400

        day_offsets = self.sampler.rng.integers(0, total_days, size=size, dtype=np.int64) * 86400
        chosen_hours = self.sampler.rng.choice(hours.astype(np.int64), size=size, p=hour_probs)
        sec_in_hour = self.sampler.rng.integers(0, 3600, size=size, dtype=np.int64)

        ts = start_day_base + day_offsets + chosen_hours * 3600 + sec_in_hour
        return np.clip(ts, start_sec, end_sec - 1)

    def _exclude_pause_windows(
        self,
        seconds: np.ndarray,
        start_sec: int,
        end_sec: int,
        pause_windows: List[List[str]],
    ) -> np.ndarray:
        """Re-samples timestamps falling inside configured pause windows."""
        parsed_windows = [
            (
                int(np.datetime64(w[0], "s").astype("int64")),
                int(np.datetime64(w[1], "s").astype("int64")),
            )
            for w in pause_windows
            if len(w) == 2
        ]
        if not parsed_windows:
            return seconds

        mask = np.zeros(len(seconds), dtype=bool)
        for w_start, w_end in parsed_windows:
            mask |= (seconds >= w_start) & (seconds < w_end)

        # Up to 10 vectorized rejection passes
        for _ in range(10):
            n_bad = int(mask.sum())
            if n_bad == 0:
                break
            seconds[mask] = self.sampler.rng.integers(start_sec, end_sec, size=n_bad, dtype=np.int64)
            mask[:] = False
            for w_start, w_end in parsed_windows:
                mask |= (seconds >= w_start) & (seconds < w_end)

        return seconds

    def apply_temporal_offset(
        self,
        parent_timestamps: np.ndarray,
        dep_config: TemporalDependencyConfig,
    ) -> np.ndarray:
        """
        Generates child timestamps strictly respecting parent_timestamps,
        relation ('greater_or_equal', 'greater', 'less_or_equal', 'less'),
        and offset distribution rules.
        """
        size = len(parent_timestamps)
        offset_cfg = dep_config.offset
        relation = dep_config.relation

        min_req = 1 if relation in ("greater", "less") else 0

        if not offset_cfg:
            offsets = np.full(size, min_req, dtype=np.int64)
        else:
            if offset_cfg.min_seconds < 0 or offset_cfg.max_seconds < offset_cfg.min_seconds:
                raise ValueError(
                    f"Invalid offset bounds: min={offset_cfg.min_seconds}, max={offset_cfg.max_seconds}"
                )
            eff_min = max(min_req, offset_cfg.min_seconds)
            eff_max = max(eff_min, offset_cfg.max_seconds)

            if offset_cfg.distribution == "constant":
                offsets = np.full(size, eff_min, dtype=np.int64)
            elif offset_cfg.distribution == "exponential":
                scale = offset_cfg.scale_seconds or 3600
                offsets = self.sampler.sample_exponential_offset(
                    size=size,
                    scale_seconds=scale,
                    min_seconds=eff_min,
                    max_seconds=eff_max,
                )
            elif offset_cfg.distribution == "normal":
                mean = offset_cfg.mean_seconds or 86400
                std = offset_cfg.std_seconds or (mean / 3.0)
                offsets = self.sampler.sample_normal_offset(
                    size=size,
                    mean_seconds=mean,
                    std_seconds=std,
                    min_seconds=eff_min,
                    max_seconds=eff_max,
                )
            else:
                offsets = self.sampler.sample_uniform_int(
                    low=eff_min,
                    high=eff_max,
                    size=size,
                )

        parent_secs = parent_timestamps.astype("datetime64[s]").astype("int64")
        if relation in ("greater_or_equal", "greater"):
            child_secs = parent_secs + offsets
        else:  # less_or_equal, less
            child_secs = parent_secs - offsets

        return child_secs.astype("datetime64[s]")

    def shuffle_timestamps(self, timestamps: np.ndarray) -> np.ndarray:
        """
        Permutes timestamps for A/B experiment mode (shuffle_dates=True),
        preserving marginal distribution while breaking parent-child causality.
        """
        return self.sampler.rng.permutation(timestamps)

    @staticmethod
    def validate_temporal_integrity(
        parent_timestamps: np.ndarray,
        child_timestamps: np.ndarray,
        relation: str = "greater_or_equal",
    ) -> Tuple[bool, int]:
        """
        Verifies that the temporal relation holds for 100% of rows.
        Returns: (is_valid, violation_count)
        """
        if relation == "greater_or_equal":
            violations = int(np.sum(child_timestamps < parent_timestamps))
        elif relation == "greater":
            violations = int(np.sum(child_timestamps <= parent_timestamps))
        elif relation == "less_or_equal":
            violations = int(np.sum(child_timestamps > parent_timestamps))
        elif relation == "less":
            violations = int(np.sum(child_timestamps >= parent_timestamps))
        else:
            raise ValueError(f"Unknown temporal relation: '{relation}'")

        return bool(violations == 0), violations
