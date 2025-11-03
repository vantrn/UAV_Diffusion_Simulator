from dataclasses import dataclass, field

@dataclass
class SimConfig:
    dt: float = 0.1
    steps: int = 300
    seed: int = 42

@dataclass
class NoiseConfig:
    process_sigma_pos: float = 0.05
    process_sigma_vel: float = 0.02
    meas_sigma_range: float = 2.0
    meas_sigma_bearing: float = 0.02
    meas_sigma_elev: float = 0.02

@dataclass
class DiffusionConfig:
    use: bool = True          # ← ON
    T: int = 50
    hidden: int = 64
    lr: float = 1e-3
    epochs: int = 3           # tiny but enough for our sim
    batch: int = 256
    samples: int = 16         # # of diffusion samples per update
    warmup_steps: int = 80    # for follow/intercept: train after this many steps

@dataclass
class PlotConfig:
    show: bool = True
    save_dir: str = "."

@dataclass
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    diff: DiffusionConfig = field(default_factory=DiffusionConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
