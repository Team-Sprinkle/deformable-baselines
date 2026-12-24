"""Run the installed EMPM submodule through its original training and test CLIs."""

from __future__ import annotations

import argparse
import gc
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


class OriginalEMPMTrainer:
    def __init__(
        self,
        source_root: str,
        sequence_root: str,
        output_dir: str,
        cases: list[str],
        max_samples: int | None,
        release_warp_tape: bool = False,
        input_adapter=None,
        max_iterations: int | None = None,
    ):
        self.source_root = Path(source_root).resolve()
        self.sequence_root = Path(sequence_root).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.cases = tuple(cases)
        self.max_samples = max_samples
        self.release_warp_tape = release_warp_tape
        self.input_adapter = input_adapter
        self.max_iterations = max_iterations

    def _experiments(self) -> list[dict]:
        original = yaml.safe_load(
            (self.source_root / "configs" / "experiments.yaml").read_text()
        )["experiments"]
        by_name = {experiment["case_name"]: experiment for experiment in original}
        names = (self.cases or tuple(by_name))[: self.max_samples]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate native EMPM cases")
        unknown = set(names) - by_name.keys()
        if unknown:
            raise ValueError(f"Unknown native EMPM cases: {sorted(unknown)}")

        missing = []
        required = ("final_data.pkl", "split.json", "calibrate.pkl", "metadata.json")
        for name in names:
            sequence = self.sequence_root / name
            for filename in required:
                if not (sequence / filename).is_file():
                    missing.append(str(sequence / filename))
        if missing:
            raise FileNotFoundError(
                "Native EMPM needs its preprocessed episodes and original splits. "
                "Missing files:\n" + "\n".join(missing)
            )
        return [by_name[name] for name in names]

    def fit(self, *, resolved_config=None) -> None:
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError("empm_native.max_samples must be positive or null")
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError("empm_native.max_iterations must be positive or null")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data_dir = self.output_dir / "data"
        data_dir.mkdir(exist_ok=True)
        native_sequences = data_dir / "different_types"
        if self.input_adapter is None:
            experiments = self._experiments()
            if not native_sequences.is_symlink() and not native_sequences.exists():
                native_sequences.symlink_to(self.sequence_root, target_is_directory=True)
            if native_sequences.resolve() != self.sequence_root:
                raise ValueError(f"{native_sequences} must point to {self.sequence_root}")
        else:
            if native_sequences.is_symlink():
                raise ValueError(f"Use a separate output directory for adapted data: {native_sequences}")
            experiments = self.input_adapter.prepare(native_sequences, self.cases, self.max_samples)

        with TemporaryDirectory(prefix="native-", dir=self.output_dir) as run_dir:
            run_dir = Path(run_dir)
            for name in ("configs", "scripts"):
                (run_dir / name).symlink_to(
                    self.source_root / name, target_is_directory=True
                )

            config_path = self.output_dir / "experiments.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {"data_path": str(self.output_dir), "experiments": experiments},
                    sort_keys=False,
                )
            )
            env = os.environ.copy()
            env.setdefault("PYNPUT_BACKEND", "dummy")
            env.setdefault("MPLBACKEND", "Agg")
            env.setdefault("PYVISTA_OFF_SCREEN", "true")
            commands = self.source_root / "scripts" / "train_test"

            def run(script: str, *, training: bool = False) -> None:
                flags = []
                if self.input_adapter is not None:
                    flags.append("--deform360-contacts")
                if training and self.release_warp_tape:
                    flags.append("--release-warp-tape")
                if training and self.max_iterations is not None:
                    flags.extend(("--max-iterations", str(self.max_iterations)))
                command = [sys.executable]
                if flags:
                    command.extend((str(Path(__file__).resolve()), *flags, "--"))
                subprocess.run(
                    [*command, str(commands / script), "--exp_config", str(config_path)],
                    cwd=run_dir,
                    env=env,
                    check=True,
                )

            run("train_empm.py", training=True)
            self._link_fitted_parameters(experiments)
            run("test_empm.py")

    def _link_fitted_parameters(self, experiments: list[dict]) -> None:
        # The native test command looks for a different filename than train writes.
        for experiment in experiments:
            case_dir = self.output_dir / "experiments" / experiment["case_name"]
            fit = case_dir / "train" / "optimal_param.pt"
            if not fit.is_file():
                raise FileNotFoundError(f"Native EMPM did not save {fit}")
            inference = case_dir / "best_model_param.pt"
            if inference.is_symlink() and inference.resolve() == fit:
                continue
            inference.symlink_to(Path("train") / fit.name)


def _install_tape_release() -> None:
    import torch
    from phys_sim.diff_simulator.warp_mpm.warp_mpm_wrapper import (  # type: ignore[import-not-found]
        MPMDifferentiableSimulationTrail,
    )

    backward = MPMDifferentiableSimulationTrail.backward

    def backward_and_release(ctx, gradient):
        result = backward(ctx, gradient)
        torch.cuda.synchronize(ctx.device)
        # Native EMPM does one backward per rollout. Its loop still holds the
        # previous output when it allocates the next rollout's Warp states.
        ctx.tape = None
        ctx.next_state_list = None
        gc.collect()
        return result

    MPMDifferentiableSimulationTrail.backward = staticmethod(backward_and_release)


def _run_native_script() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-warp-tape", action="store_true")
    parser.add_argument("--deform360-contacts", action="store_true")
    parser.add_argument("--max-iterations", type=int)
    separator = sys.argv.index("--")
    options = parser.parse_args(sys.argv[1:separator])
    script = Path(sys.argv[separator + 1]).resolve()
    sys.path.insert(0, str(script.parents[2]))
    if options.release_warp_tape:
        _install_tape_release()
    if options.deform360_contacts or options.max_iterations is not None:
        from phys_sim import InvPhyTrainerWarpMPM

        if options.deform360_contacts:
            from empm_deform360 import install_deform360_contacts

            install_deform360_contacts(InvPhyTrainerWarpMPM)
        if options.max_iterations is not None:
            train = InvPhyTrainerWarpMPM.train

            def limited_train(self):
                return train(self, max_iter=options.max_iterations)

            InvPhyTrainerWarpMPM.train = limited_train
    sys.argv = [str(script), *sys.argv[separator + 2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    _run_native_script()
