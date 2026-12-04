# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Model-anchored artifact layouts and publication locking."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hyper_parallel.codegen import artifact, manager
from hyper_parallel.codegen.artifact import (
    ArtifactLayout,
    artifact_generation_lock,
    ensure_artifact_dir,
    resolve_model_artifact_layout,
    write_bundle_atomic,
)
from hyper_parallel.codegen.snapshot import CodegenSnapshot, CodegenStatus
from hyper_parallel.models import registry
from tests.common.mark_utils import arg_mark

if os.name == "nt":
    import _winapi

MODELS_ROOT = Path(manager.__file__).resolve().parents[1] / "models"


class TestBuildModel:
    """Model-anchored bundles live beside their model adapter."""

    def test_layout_paths(self):
        layout = ArtifactLayout.build_model_anchored("qwen3_moe", model_name="Qwen3_Moe")
        expected = os.path.join(str(MODELS_ROOT), "qwen3_moe", "generated")
        assert layout.artifact_dir == expected
        assert layout.modeling_path == os.path.join(
            expected, "modeling_Qwen3_Moe_gen_npu.py"
        )
        assert layout.diff_path == layout.modeling_path + ".diff"
        assert layout.init_path == os.path.join(expected, "__init__.py")

    def test_missing_model_dir_warns_and_anchors_per_model_type(self, caplog):
        with caplog.at_level("WARNING", logger="hyper_parallel.codegen.artifact"):
            layout = ArtifactLayout.build_model_anchored("some_new_model")
        assert layout.artifact_dir == os.path.join(
            str(MODELS_ROOT), "some_new_model", "generated"
        )
        assert "some_new_model" in caplog.text
        assert "hyper_parallel/models" in caplog.text

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("model_type", ["qwen3_moe", "xlm-roberta", "Model_2", "_custom", "123"])
    def test_safe_model_types_preserve_their_names(self, model_type):
        """Feature: Model-anchored artifact layout.
        Description: Resolve safe unregistered family names without normalization.
        Expectation: Each name is preserved in its own bundle path.
        """
        layout = ArtifactLayout.build_model_anchored(model_type)
        expected = MODELS_ROOT / model_type / "generated"
        assert Path(layout.artifact_dir) == expected, f"expected={expected}, got={layout.artifact_dir}"

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("model_type", [
        "", ".", "..", "../outside", "../../outside", "a/../b", "a/b", "a\\b",
        "..\\outside", "....\\evil", "../../../tmp/evil", "evil/../../tmp",
        "/tmp/outside", "\\outside", "C:\\outside", "C:outside",
        "\\\\server\\share", "//server/share", "model:stream", "model.", "model ",
        " model", "model\n", "model\x00", "model%2foutside", "模型", None, 123, Path("model"),
    ])
    def test_invalid_model_type_is_rejected(self, model_type):
        """Feature: Model type validation.
        Description: Pass paths, malformed names and non-string values to both entry points.
        Expectation: Each invalid input raises ValueError before constructing a layout.
        """
        for resolve in (registry.validate_model_type, registry.family_dir_for_model_type,
                        registry.artifact_model_type, ArtifactLayout.build_model_anchored,
                        resolve_model_artifact_layout):
            with pytest.raises(ValueError, match="model_type"):
                resolve(model_type)

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("path_kind", ["parent", "absolute", "nested"])
    def test_resolved_boundary_rejects_escape_without_token_validation(self, tmp_path, monkeypatch, path_kind):
        """Feature: Independent filesystem boundary validation.
        Description: Bypass token validation and resolve absolute, parent-relative and nested paths.
        Expectation: The normalized directory boundary independently rejects every invalid layout.
        """
        monkeypatch.setattr(artifact, "__file__", str(tmp_path / "package" / "codegen" / "artifact.py"))
        monkeypatch.setattr(artifact, "validate_model_type", lambda value: value)
        paths = {"parent": "../outside", "absolute": str(tmp_path / "outside"), "nested": "a/b"}
        with pytest.raises(ValueError, match="model_type"):
            ArtifactLayout.build_model_anchored(paths[path_kind])
        remaining = list(tmp_path.iterdir())
        assert not remaining, f"expected no filesystem changes, got={remaining}"

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("link_kind", ["family", "generated"])
    @pytest.mark.parametrize("target_kind", ["outside", "other_family", "same_family"])
    def test_symlink_cannot_redirect_bundle(self, tmp_path, monkeypatch, link_kind, target_kind):
        """Feature: Artifact path confinement.
        Description: Redirect a family or bundle to an outside or alternate internal directory.
        Expectation: Resolution raises ValueError and leaves the link target untouched.
        """
        package = tmp_path / "hyper_parallel"
        models = package / "models"
        models.mkdir(parents=True)
        family = models / "custom"
        if target_kind == "outside":
            target = tmp_path / "outside"
        elif target_kind == "other_family":
            target = models / "other" / "generated" if link_kind == "generated" else models / "other"
        else:
            target = family / "alternate" if link_kind == "generated" else models / "nested" / "custom"
        target.mkdir(parents=True)
        link = family
        if link_kind == "generated":
            family.mkdir(exist_ok=True)
            link = family / "generated"
        if os.name == "nt":
            # Junctions exercise path redirection without symlink privileges.
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
        monkeypatch.setattr(artifact, "__file__", str(package / "codegen" / "artifact.py"))

        with pytest.raises(ValueError, match="model_type"):
            ArtifactLayout.build_model_anchored("custom")
        remaining = list(target.iterdir())
        assert not remaining, f"expected no writes to redirected target={target}, got={remaining}"

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("absolute", [False, True])
    def test_manager_rejects_escape_before_replacing_existing_bundle(self, tmp_path, monkeypatch, absolute):
        """Feature: Snapshot publication path validation.
        Description: Publish a snapshot whose model type targets an outside bundle.
        Expectation: Publication raises ValueError and preserves all existing outside files.
        """
        package = tmp_path / "hyper_parallel"
        (package / "models").mkdir(parents=True)
        outside = package / "outside"
        existing = outside / "generated" / "keep.txt"
        existing.parent.mkdir(parents=True)
        existing.write_text("original", encoding="utf-8")
        model_type = str(outside) if absolute else "../outside"
        snapshot = CodegenSnapshot(
            status=CodegenStatus.NOT_REQUIRED,
            source={"model_type": model_type, "file_path": "modeling_custom.py"},
        )
        monkeypatch.setattr(artifact, "__file__", str(package / "codegen" / "artifact.py"))
        monkeypatch.setattr(manager, "emit_bundle", lambda *_args: {"modeling_custom.py": "new"})

        with pytest.raises(ValueError, match="model_type"):
            manager.ensure_codegen_artifact_from_snapshot(snapshot)
        actual = existing.read_text(encoding="utf-8")
        assert actual == "original", f"expected=original, got={actual}"
        remaining = sorted(path.relative_to(outside).as_posix() for path in outside.rglob("*"))
        expected = ["generated", "generated/keep.txt"]
        assert remaining == expected, f"expected={expected}, got={remaining}"

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_safe_unknown_model_can_publish_bundle(self, tmp_path, monkeypatch):
        """Feature: Unknown model bundle publication.
        Description: Publish a bundle for a safe family whose directory does not exist.
        Expectation: Atomic publication creates the expected bundle with unchanged content.
        """
        package = tmp_path / "hyper_parallel"
        monkeypatch.setattr(artifact, "__file__", str(package / "codegen" / "artifact.py"))
        layout = ArtifactLayout.build_model_anchored("new-model_2", model_name="Custom")
        write_bundle_atomic(layout, {"modeling_Custom_gen_npu.py": "# generated\n"})
        expected = package / "models" / "new-model_2" / "generated"
        assert Path(layout.artifact_dir) == expected, f"expected={expected}, got={layout.artifact_dir}"
        actual = Path(layout.modeling_path).read_text(encoding="utf-8")
        assert actual == "# generated\n", f"expected='# generated\\n', got={actual!r}"

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("explicit_output", [False, True])
    @pytest.mark.parametrize("status", [CodegenStatus.DERIVED, CodegenStatus.NOT_REQUIRED])
    @pytest.mark.parametrize("model_type", [
        "../../../tmp/evil", "/tmp/evil", "..\\..\\evil", "C:\\evil", "C:evil",
        "\\\\server\\share", "\\\\?\\C:\\evil", "qwen3/../../outside", "../models_backup/evil",
        "....\\evil", "evil/../../tmp", "", 0, False, Path("model"),
    ])
    def test_manager_rejects_payload_before_any_filesystem_side_effect(self, tmp_path, monkeypatch,
                                                                     status, model_type, explicit_output):
        """Feature: Publication validation for both snapshot states.
        Description: Send malicious model types through registry alias lookup and manager publication.
        Expectation: Validation raises before directory creation, locking, cleanup or emission.
        """
        snapshot = CodegenSnapshot(status=status, source={"model_type": model_type, "file_path": "modeling.py"})
        monkeypatch.setattr(artifact, "__file__", str(tmp_path / "package" / "codegen" / "artifact.py"))

        def _unexpected_side_effect(*_args: object, **_kwargs: object) -> None:
            """Fail if invalid metadata reaches any publication side effect."""
            pytest.fail(f"invalid model_type={model_type!r} reached a publication side effect")

        for name in ("artifact_model_type", "family_dir_for_model_type", "resolve_model_artifact_layout",
                     "resolve_default_artifact_layout", "ensure_artifact_dir", "artifact_generation_lock",
                     "clean_temp_artifacts", "emit_bundle", "write_bundle_atomic"):
            monkeypatch.setattr(manager, name, _unexpected_side_effect)

        with pytest.raises(ValueError, match="model_type"):
            manager.ensure_codegen_artifact_from_snapshot(
                snapshot, str(tmp_path / "explicit") if explicit_output else None,
            )
        remaining = list(tmp_path.iterdir())
        assert not remaining, f"expected no filesystem changes, got={remaining}"


class TestModelTypeRegistryBoundaries:
    """Model identity validation preserves aliases and provider discovery."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("model_type,family,token", [
        ("deepseek_v3", "deepseek_v3", "Deepseek_V3"),
        ("kimik25", "kimi_k26", "Kimi_K26"),
        ("kimi_k25", "kimi_k26", "Kimi_K26"),
        ("new-model_2", "new-model_2", "New_Model_2"),
    ])
    def test_safe_names_and_aliases_publish_to_expected_family(self, tmp_path, monkeypatch,
                                                             model_type, family, token):
        """Feature: Safe model identities and aliases.
        Description: Publish known, aliased and safe unknown identities through the manager.
        Expectation: The intended family and public modeling name are preserved.
        """
        actual_family = registry.family_dir_for_model_type(model_type)
        assert actual_family == family, f"expected={family}, got={actual_family}"
        monkeypatch.setattr(artifact, "__file__", str(tmp_path / "package" / "codegen" / "artifact.py"))
        monkeypatch.setattr(
            manager, "emit_bundle", lambda layout, _context: {Path(layout.modeling_path).name: "# ok\n"},
        )
        snapshot = CodegenSnapshot(
            status=CodegenStatus.NOT_REQUIRED, source={"model_type": model_type, "file_path": "modeling.py"},
        )

        layout = manager.ensure_codegen_artifact_from_snapshot(snapshot)
        expected = tmp_path / "package" / "models" / family / "generated" / f"modeling_{token}_gen_npu.py"
        assert Path(layout.modeling_path) == expected, f"expected={expected}, got={layout.modeling_path}"
        actual = expected.read_text(encoding="utf-8")
        assert actual == "# ok\n", f"expected='# ok\\n', got={actual!r}"

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    @pytest.mark.parametrize("mapping_name,resolve", [
        ("_FAMILY_DIR_ALIASES", registry.family_dir_for_model_type),
        ("_ARTIFACT_MODEL_TYPE_ALIASES", registry.artifact_model_type),
    ])
    def test_alias_targets_are_validated(self, monkeypatch, mapping_name, resolve):
        """Feature: Alias target validation.
        Description: Supply a path as the mapped target of an otherwise valid alias.
        Expectation: Resolution rejects the invalid target rather than forwarding it.
        """
        monkeypatch.setitem(getattr(registry, mapping_name), "kimik25", "../outside")
        with pytest.raises(ValueError, match="model_type"):
            resolve("kimik25")

    @arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_provider_discovery_keeps_python_identifier_filter(self, tmp_path, monkeypatch):
        """Feature: Provider directory discovery.
        Description: Scan valid, hidden and non-identifier family directories.
        Expectation: Only the visible Python identifier is considered a provider.
        """
        models = tmp_path / "models"
        for family in ("safe_model", "dotted.model", "hyphen-model", "_hidden", "123model"):
            registration = models / family / "adapter" / "registration.py"
            registration.parent.mkdir(parents=True)
            registration.write_text("", encoding="utf-8")
        monkeypatch.setattr(registry, "__file__", str(models / "registry.py"))
        monkeypatch.setattr(registry, "_DISCOVERED_PROVIDERS", None)

        providers = registry._discover_family_providers()  # pylint: disable=protected-access
        expected = {"safemodel": "hyper_parallel.models.safe_model.adapter.registration"}
        assert providers == expected, f"expected={expected}, got={providers}"


class TestResolveModelArtifactLayout:
    """Each model type owns one bundle directory."""

    def test_known_model_type(self):
        layout = resolve_model_artifact_layout("qwen3_moe")
        assert layout.artifact_dir == os.path.join(
            str(MODELS_ROOT), "qwen3_moe", "generated"
        )

    def test_one_dir_per_model_type_no_alias(self, caplog):
        with caplog.at_level("WARNING", logger="hyper_parallel.codegen.artifact"):
            layout_v2 = resolve_model_artifact_layout("deepseek_v2")
        layout_v3 = resolve_model_artifact_layout("deepseek_v3")
        assert layout_v2.artifact_dir != layout_v3.artifact_dir

    def test_unknown_model_type_gets_its_own_dir(self):
        layout = resolve_model_artifact_layout("no_such_model_type")
        assert layout.artifact_dir == os.path.join(
            str(MODELS_ROOT), "no_such_model_type", "generated"
        )


class TestEnsureArtifactDirGuard:
    """A read-only install gets a readable error."""

    def test_unwritable_directory_raises_helpful_error(self, tmp_path, monkeypatch):
        layout = ArtifactLayout.build_default(str(tmp_path / "generated"))

        def _raise_unwritable(self, parents=False, exist_ok=False):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(Path, "mkdir", _raise_unwritable)
        with pytest.raises(RuntimeError, match="pip install -e ."):
            ensure_artifact_dir(layout)


class TestArtifactPublication:
    """Independent single-process publishers serialize bundle writes."""

    @staticmethod
    def _layout_and_lock(tmp_path):
        layout = ArtifactLayout.build_default(str(tmp_path / "generated"))
        lock_path = tmp_path / ".generated.codegen.lock"
        return layout, lock_path

    def test_generation_lock_records_pid_and_cleans_up(self, tmp_path):
        layout, lock_path = self._layout_and_lock(tmp_path)

        with artifact_generation_lock(layout):
            assert lock_path.read_text(encoding="ascii") == str(os.getpid())
            with pytest.raises(TimeoutError, match="artifact lock"):
                with artifact_generation_lock(layout, timeout_s=0):
                    pass

        assert not lock_path.exists()

    def test_generation_lock_recovers_dead_owner(self, tmp_path, monkeypatch):
        layout, lock_path = self._layout_and_lock(tmp_path)
        lock_path.write_text("43210", encoding="ascii")
        monkeypatch.setattr(artifact, "_pid_is_alive", lambda pid: pid != 43210)

        with artifact_generation_lock(layout, timeout_s=0):
            assert lock_path.read_text(encoding="ascii") == str(os.getpid())

        assert not lock_path.exists()

    def test_generation_lock_preserves_live_owner(self, tmp_path, monkeypatch):
        layout, lock_path = self._layout_and_lock(tmp_path)
        lock_path.write_text("43210", encoding="ascii")
        monkeypatch.setattr(artifact, "_pid_is_alive", lambda _pid: True)

        with pytest.raises(TimeoutError, match="artifact lock"):
            with artifact_generation_lock(layout, timeout_s=0):
                pass

        assert lock_path.read_text(encoding="ascii") == "43210"

    def test_recent_incomplete_lock_is_not_reclaimed(self, tmp_path):
        layout, lock_path = self._layout_and_lock(tmp_path)
        lock_path.write_text("", encoding="ascii")

        with pytest.raises(TimeoutError, match="artifact lock"):
            with artifact_generation_lock(layout, timeout_s=0):
                pass

        assert lock_path.exists()
