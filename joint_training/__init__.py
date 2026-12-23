"""PhysGM + EMPM joint-training utilities."""

from .model import UnifiedLossRouter, UnifiedLossWeights, UnifiedPhysGMModel
from .backends import (
    BackendConfig,
    CommonPhysicsHead,
    PhysGMBackend,
    Splatt3RBackend,
    build_geometry_backend,
)
from .dynamic import (
    PostMPMLossRouter,
    PostMPMLossWeights,
    UnifiedDynamicModel,
)
from .dataloader import UnifiedDataLoader, UnifiedDataLoaderConfig
from .losses import UnifiedTrainingLoss
from .loss_components import (
    ChamferTrajectoryLoss,
    DynamicRenderingLoss,
    DynamicLPIPSLoss,
    PhysicsLabelLoss,
    TrackedTrajectoryLoss,
)
from .model_wrapper import UnifiedModelWrapper
from .empm_simulator import (
    DifferentiableMPM,
    DualPathEMPMSimulator,
    EMPMDifferentiableSimulator,
    EMPMMaterialHead,
    EMPMSimulatorConfig,
)
from .rendering import PhysGMDynamicRenderer
from .validation import PipelineValidationConfig, PipelineValidator

__all__ = [
    "BackendConfig",
    "CommonPhysicsHead",
    "ChamferTrajectoryLoss",
    "DifferentiableMPM",
    "DualPathEMPMSimulator",
    "EMPMDifferentiableSimulator",
    "EMPMMaterialHead",
    "EMPMSimulatorConfig",
    "PhysGMBackend",
    "PhysicsLabelLoss",
    "PhysGMDynamicRenderer",
    "PostMPMLossRouter",
    "PostMPMLossWeights",
    "PipelineValidationConfig",
    "PipelineValidator",
    "Splatt3RBackend",
    "TrackedTrajectoryLoss",
    "UnifiedDynamicModel",
    "UnifiedDataLoader",
    "UnifiedDataLoaderConfig",
    "UnifiedModelWrapper",
    "UnifiedTrainingLoss",
    "DynamicRenderingLoss",
    "DynamicLPIPSLoss",
    "UnifiedLossRouter",
    "UnifiedLossWeights",
    "UnifiedPhysGMModel",
    "build_geometry_backend",
]
