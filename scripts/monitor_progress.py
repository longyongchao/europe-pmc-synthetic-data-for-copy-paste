#!/usr/bin/env python3
"""
Progress Monitoring Dashboard for Data Synthesis Pipeline

Provides real-time progress tracking including:
- Progress percentage and count
- Success/failure rates
- ETA calculation
- Current stage tracking
- Resource usage monitoring

Usage:
    from scripts.monitor_progress import ProgressMonitor

    monitor = ProgressMonitor(total_samples=2000)
    monitor.start()

    for i in range(2000):
        monitor.update_sample_start(f"sample_{i:04d}")
        # ... process sample
        monitor.update_sample_complete(success=True, quality_score=0.95)
        monitor.refresh()

    monitor.finish()
"""

import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from dataclasses import dataclass, field


@dataclass
class SampleStatus:
    """Status of a single sample"""
    sample_id: str
    status: str  # "pending", "processing", "completed", "failed"
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error: Optional[str] = None
    quality_score: Optional[float] = None


@dataclass
class ProgressSnapshot:
    """Snapshot of current progress"""
    total_samples: int
    completed_samples: int
    failed_samples: int
    success_rate: float
    progress_percent: float
    elapsed_seconds: float
    eta_seconds: float
    current_sample_id: Optional[str]
    current_stage: Optional[str]
    samples_per_second: float
    api_calls: int
    total_tokens: int
    estimated_cost_usd: float


class ProgressMonitor:
    """
    Real-time progress monitoring dashboard

    Features:
    - Progress bar with percentage
    - Success/failure rate tracking
    - ETA calculation based on throughput
    - Current sample and stage display
    - Resource usage (API calls, tokens, cost)
    - Auto-refresh with configurable interval
    """

    def __init__(
        self,
        total_samples: int,
        refresh_interval: float = 0.5,
        show_bar: bool = True,
        show_details: bool = True,
        show_stage: bool = True
    ):
        """
        Initialize progress monitor

        Args:
            total_samples: Total number of samples to generate
            refresh_interval: Minimum seconds between screen refreshes
            show_bar: Show progress bar
            show_details: Show detailed statistics
            show_stage: Show current stage information
        """
        self.total_samples = total_samples
        self.refresh_interval = refresh_interval
        self.show_bar = show_bar
        self.show_details = show_details
        self.show_stage = show_stage

        # State
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.last_refresh_time: Optional[datetime] = None

        self.completed_samples = 0
        self.failed_samples = 0
        self.current_sample_id: Optional[str] = None
        self.current_stage: Optional[str] = None

        # Resource tracking
        self.api_calls = 0
        self.total_tokens = 0
        self.estimated_cost_usd = 0.0

        # For ETA calculation
        self.sample_timestamps: List[tuple] = []  # (sample_num, timestamp)

    def start(self) -> None:
        """Start progress monitoring"""
        self.start_time = datetime.utcnow()
        self.last_refresh_time = self.start_time
        self._refresh_display(force=True)

    def update_sample_start(self, sample_id: str, stage: Optional[str] = None) -> None:
        """
        Update that a new sample is being processed

        Args:
            sample_id: Sample identifier
            stage: Current pipeline stage
        """
        self.current_sample_id = sample_id
        if stage:
            self.current_stage = stage

    def update_sample_complete(
        self,
        success: bool,
        quality_score: Optional[float] = None,
        error: Optional[str] = None,
        api_calls: int = 0,
        tokens_used: int = 0,
        cost_usd: float = 0.0
    ) -> None:
        """
        Update that a sample completed processing

        Args:
            success: Whether sample succeeded
            quality_score: Quality score (if applicable)
            error: Error message (if failed)
            api_calls: Number of API calls made
            tokens_used: Number of tokens consumed
            cost_usd: Estimated cost in USD
        """
        self.completed_samples += 1
        if not success:
            self.failed_samples += 1

        self.api_calls += api_calls
        self.total_tokens += tokens_used
        self.estimated_cost_usd += cost_usd

        # Record timestamp for ETA calculation
        elapsed = (datetime.utcnow() - self.start_time).total_seconds() if self.start_time else 0
        self.sample_timestamps.append((self.completed_samples, time.time()))

        # Keep only last 100 timestamps for sliding window
        if len(self.sample_timestamps) > 100:
            self.sample_timestamps = self.sample_timestamps[-100:]

    def update_stage(self, stage: str) -> None:
        """
        Update current stage

        Args:
            stage: New stage name
        """
        self.current_stage = stage

    def refresh(self, force: bool = False) -> None:
        """
        Refresh the display

        Args:
            force: Force refresh regardless of interval
        """
        now = datetime.utcnow()

        if force or not self.last_refresh_time or \
           (now - self.last_refresh_time).total_seconds() >= self.refresh_interval:
            self._refresh_display(force=force)
            self.last_refresh_time = now

    def _refresh_display(self, force: bool = False) -> None:
        """Refresh the progress display"""
        snapshot = self.get_snapshot()

        # Clear screen (only on forced refresh or every 10th refresh)
        if force or self.completed_samples % 10 == 0:
            self._clear_screen()

        # Build display
        lines = []

        if self.show_bar:
            lines.append(self._render_progress_bar(snapshot))

        if self.show_details:
            lines.extend(self._render_details(snapshot))

        if self.show_stage and snapshot.current_sample_id:
            lines.append(self._render_current_stage(snapshot))

        # Print display
        display = "\n".join(lines)
        print(display, end="\r\033[K" * len(lines))  # Clear lines after cursor

        # Move cursor to start
        sys.stdout.write(f"\033[{len(lines)}F")  # Move cursor up

    def _clear_screen(self) -> None:
        """Clear terminal screen"""
        print("\033[2J\033[H", end="")

    def _render_progress_bar(self, snapshot: ProgressSnapshot) -> str:
        """Render progress bar"""
        width = 50
        filled = int(width * snapshot.progress_percent / 100)
        bar = "█" * filled + "░" * (width - filled)

        return (
            f"Progress: [{bar}] "
            f"{snapshot.completed_samples}/{snapshot.total_samples} "
            f"({snapshot.progress_percent:.1f}%) | "
            f"ETA: {self._format_duration(snapshot.eta_seconds)}"
        )

    def _render_details(self, snapshot: ProgressSnapshot) -> List[str]:
        """Render detailed statistics"""
        lines = [
            "",
            f"✓ Passed: {snapshot.completed_samples - snapshot.failed_samples} ({snapshot.success_rate:.1%})",
            f"✗ Failed: {snapshot.failed_samples}",
            f"⚡ Speed: {snapshot.samples_per_second:.2f} samples/sec"
        ]

        if self.current_stage:
            lines.append(f"⚙️  Current Stage: {self.current_stage}")

        # Resource usage
        if snapshot.api_calls > 0 or snapshot.total_tokens > 0:
            lines.extend([
                "",
                "📊 Resources:",
                f"  API Calls: {snapshot.api_calls:,}",
                f"  Tokens: {snapshot.total_tokens:,}",
                f"  Cost: ${snapshot.estimated_cost_usd:.4f} USD"
            ])

        # Timing
        lines.extend([
            "",
            f"⏱️  Elapsed: {self._format_duration(snapshot.elapsed_seconds)}"
        ])

        return lines

    def _render_current_stage(self, snapshot: ProgressSnapshot) -> str:
        """Render current stage information"""
        return f"📍 Processing: {snapshot.current_sample_id}"

    def _format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = int(seconds / 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds / 3600)
            minutes = int((seconds % 3600) / 60)
            return f"{hours}h {minutes}m"

    def get_snapshot(self) -> ProgressSnapshot:
        """Get current progress snapshot"""
        if not self.start_time:
            raise RuntimeError("Monitor not started. Call start() first.")

        now = datetime.utcnow()
        elapsed = (now - self.start_time).total_seconds()

        # Calculate ETA
        eta_seconds = self._calculate_eta(elapsed)

        # Calculate throughput
        samples_per_second = self.completed_samples / elapsed if elapsed > 0 else 0

        return ProgressSnapshot(
            total_samples=self.total_samples,
            completed_samples=self.completed_samples,
            failed_samples=self.failed_samples,
            success_rate=(self.completed_samples - self.failed_samples) / self.completed_samples if self.completed_samples > 0 else 0,
            progress_percent=(self.completed_samples / self.total_samples) * 100,
            elapsed_seconds=elapsed,
            eta_seconds=eta_seconds,
            current_sample_id=self.current_sample_id,
            current_stage=self.current_stage,
            samples_per_second=samples_per_second,
            api_calls=self.api_calls,
            total_tokens=self.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd
        )

    def _calculate_eta(self, elapsed_seconds: float) -> float:
        """Calculate ETA based on recent throughput"""
        if self.completed_samples == 0 or elapsed_seconds == 0:
            return 0.0

        # Use sliding window for more accurate ETA
        if len(self.sample_timestamps) >= 2:
            # Calculate throughput from last 10 samples (or all if less than 10)
            window_size = min(10, len(self.sample_timestamps))
            recent = self.sample_timestamps[-window_size:]

            time_span = recent[-1][1] - recent[0][1]
            samples_completed = recent[-1][0] - recent[0][0]

            if time_span > 0:
                samples_per_second = samples_completed / time_span
                if samples_per_second > 0:
                    remaining = self.total_samples - self.completed_samples
                    return remaining / samples_per_second

        # Fallback to average throughput
        samples_per_second = self.completed_samples / elapsed_seconds
        remaining = self.total_samples - self.completed_samples
        return remaining / samples_per_second if samples_per_second > 0 else 0.0

    def finish(self) -> None:
        """Finish progress monitoring and show final summary"""
        self.end_time = datetime.utcnow()

        # Final refresh
        self._refresh_display(force=True)

        # Move cursor past the progress display
        print("\033[20F", end="")  # Move cursor down
        print("\n" + "=" * 60)
        print("BATCH GENERATION COMPLETE")
        print("=" * 60)

        snapshot = self.get_snapshot()
        print(f"\n📊 Final Statistics:")
        print(f"  Total Samples: {self.total_samples}")
        print(f"  Passed: {snapshot.completed_samples - snapshot.failed_samples}")
        print(f"  Failed: {snapshot.failed_samples}")
        print(f"  Success Rate: {snapshot.success_rate:.1%}")
        print(f"\n⏱️  Timing:")
        print(f"  Duration: {self._format_duration(snapshot.elapsed_seconds)}")
        print(f"  Average Speed: {snapshot.samples_per_second:.2f} samples/sec")
        print(f"\n💰 Resources:")
        print(f"  API Calls: {snapshot.api_calls:,}")
        print(f"  Tokens: {snapshot.total_tokens:,}")
        print(f"  Estimated Cost: ${snapshot.estimated_cost_usd:.2f} USD")
        print("=" * 60 + "\n")

    def print_summary(self) -> None:
        """Print summary without clearing screen"""
        snapshot = self.get_snapshot()

        print(f"\nProgress: {snapshot.completed_samples}/{snapshot.total_samples} ({snapshot.progress_percent:.1f}%) | ETA: {self._format_duration(snapshot.eta_seconds)}")
        print(f"✓ Passed: {snapshot.completed_samples - snapshot.failed_samples} ({snapshot.success_rate:.1%})")
        print(f"✗ Failed: {snapshot.failed_samples}")
        if self.current_stage:
            print(f"Current Stage: {self.current_stage}")
        print(f"API Calls: {snapshot.api_calls:,} | Tokens: {snapshot.total_tokens:,} | Cost: ${snapshot.estimated_cost_usd:.4f} USD")


if __name__ == "__main__":
    # Test the progress monitor

    print("Testing ProgressMonitor...\n")

    monitor = ProgressMonitor(total_samples=100)
    monitor.start()

    # Simulate batch generation
    import random

    for i in range(100):
        sample_id = f"sample_{i:04d}"
        monitor.update_sample_start(sample_id, stage="generate_question")

        # Simulate processing time
        time.sleep(0.02 + random.random() * 0.03)

        # Simulate some failures
        success = random.random() > 0.1  # 90% success rate
        quality_score = random.uniform(0.7, 0.99) if success else None

        monitor.update_sample_complete(
            success=success,
            quality_score=quality_score,
            api_calls=random.randint(3, 6),
            tokens_used=random.randint(500, 2000),
            cost_usd=random.uniform(0.001, 0.01)
        )

        monitor.refresh()

        # Update stage occasionally
        if i % 3 == 0:
            monitor.update_stage("build_kg")
        elif i % 3 == 1:
            monitor.update_stage("generate_question")
        else:
            monitor.update_stage("validate_quality")

    monitor.finish()

    print("✓ Test complete")
