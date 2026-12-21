"""Check that weekly bundles include lab solutions, retain exclusions, and respect the release scope."""
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_week", ROOT / "scripts/build_week.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class WeeklyBundleTests(unittest.TestCase):
    def test_student_and_reference_files_are_both_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            student = b'# TODO: implement the lab function\n'
            solution = b'return 42\n'
            (source / "Compute.jl").write_bytes(student)
            (source / "Compute-solution.jl").write_bytes(solution)
            bundle = root / "bundle"
            builder.copy_student_path(source, bundle / "weeks/week-05/L5b/src", set())
            builder.validate_bundle(bundle)
            self.assertEqual((bundle / "weeks/week-05/L5b/src/Compute.jl").read_bytes(), student)
            self.assertEqual((bundle / "weeks/week-05/L5b/src/Compute-solution.jl").read_bytes(), solution)

    def test_archive_compresses_and_is_reproducible(self):
        # the week 8 data files fill 44 MB uncompressed, above the 30 MB bundle limit -
        import zipfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "CHEME-5820-Spring-2027-Week-99.0"
            bundle.mkdir()
            content = b"0,0,0,0,0,0,0,0,255,0,0,0\n" * 50_000
            (bundle / "data.csv").write_bytes(content)
            first = root / "first.zip"
            second = root / "second.zip"
            builder.write_zip(bundle, first)
            builder.write_zip(bundle, second)
            self.assertLess(first.stat().st_size, len(content) // 10)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(archive.read(f"{bundle.name}/data.csv"), content)

    def test_explicit_instructor_exclusions_still_apply(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            private = source / "instructor"
            private.mkdir()
            (private / "notes.md").write_text("Instructor notes")
            (source / "Compute-solution.jl").write_text("return 42\n")
            bundle = root / "bundle"
            builder.copy_student_path(source, bundle, {private.resolve()})
            builder.validate_bundle(bundle)
            self.assertFalse((bundle / "instructor").exists())
            self.assertTrue((bundle / "Compute-solution.jl").is_file())

    def test_instructor_directory_is_rejected_if_copied(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            (bundle / "instructor").mkdir()
            with self.assertRaisesRegex(builder.BuildError, "prohibited path"):
                builder.validate_bundle(bundle)

    def test_author_machine_paths_in_solutions_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            (bundle / "Compute-solution.jl").write_text('include("/Users/instructor/local.jl")\n')
            with self.assertRaisesRegex(builder.BuildError, "author-machine path"):
                builder.validate_bundle(bundle)

    def test_every_reference_solution_is_selected_by_its_manifest(self):
        references = sorted((ROOT / "weeks").glob("week-*/*/src/*-solution.jl"))
        if not references:
            self.skipTest("no lab has a reference solution yet")
        for reference in references:
            with self.subTest(reference=reference.relative_to(ROOT)):
                week = reference.parents[2]
                manifest = tomllib.loads((week / "release.toml").read_text())
                exclusions = {(week / p).resolve() for p in manifest.get("instructor_only_paths", [])}
                self.assertFalse(builder.is_excluded(reference, exclusions))
                if manifest.get("cadence") == "meeting":
                    # A partial release may not have reached this meeting yet; it is
                    # selected once the patch number does, provided it is a meeting folder.
                    meeting = reference.relative_to(week).parts[0]
                    self.assertIn(meeting, builder.meeting_folders(week))
                else:
                    selected = [(week / p).resolve() for p in manifest["student_paths"]]
                    self.assertTrue(any(p == reference or p in reference.parents for p in selected))
                self.assertTrue(reference.with_name(reference.name.replace("-solution.jl", ".jl")).is_file())


    def test_course_settings_name_the_bundle(self):
        settings = builder.course_settings()
        self.assertEqual(settings["title"], "CHEME 5820")
        self.assertEqual(builder.bundle_name(settings, 1, 0), "CHEME-5820-Spring-2027-Week-01.0")

    def test_missing_course_setting_is_an_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "course.toml"
            path.write_text('number = "5820"\ntitle = "CHEME 5820"\n')
            with self.assertRaises(builder.BuildError):
                builder.course_settings(path)

    def test_bundle_readme_names_this_course(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            week = _week_with_meetings(root, "L1b", "L1c", "L1d")
            scope = builder.release_scope({}, week, 1, 0)
            builder.write_bundle_readme(root, 1, "week-01.0", "Clustering", scope)
            text = (root / "README.md").read_text()
            self.assertTrue(text.startswith("# CHEME 5820 Spring 2027: Week 01"))
            self.assertNotIn("5800", text)
            self.assertNotIn("Fall 2026", text)

    def test_setup_instructions_fit_every_julia_version(self):
        # Students install the current Julia release, so no instruction may ask for one version,
        # and every notebook asks for the kernel that Setup.jl adds.
        self.assertIn("Setup.jl", builder.ROOT_FILES)
        self.assertIn('specname = "julia-cheme5820"', (ROOT / "Setup.jl").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            week = _week_with_meetings(root, "L1b")
            scope = builder.release_scope({}, week, 1, 0)
            builder.write_bundle_readme(root, 1, "week-01.0", "Clustering", scope)
            texts = [(root / "README.md").read_text(), (ROOT / "README.md").read_text()]
        for text in texts:
            self.assertIn("**Julia (CHEME 5820)**", text)
        texts += [path.read_text() for path in sorted((ROOT / "weeks").glob("week-*/README.md"))]
        for text in texts:
            self.assertIn("julia Setup.jl", text)
            self.assertIsNone(re.search(r"(Install|choose) (\*\*)?Julia 1\.\d+", text))
        for path in sorted((ROOT / "weeks").glob("week-*/*/*.ipynb")):
            with self.subTest(notebook=path.name):
                name = json.loads(path.read_text(encoding="utf-8"))["metadata"]["kernelspec"]["name"]
                self.assertEqual(name, "julia-cheme5820")

    def test_week_zero_onboarding_folder_is_a_meeting(self):
        # The release workflow checks the notebooks of the included meetings, so week 0 must list W0a.
        with tempfile.TemporaryDirectory() as temporary:
            week = Path(temporary) / "week-00"
            (week / "W0a").mkdir(parents=True)
            scope = builder.release_scope({}, week, 0, 0)
            self.assertEqual(scope["included"], ["W0a"])

    def test_solution_section_appears_only_with_solutions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            week = _week_with_meetings(root, "L1b", "L1c", "L1d")
            scope = builder.release_scope({}, week, 1, 0)
            builder.write_bundle_readme(root, 1, "week-01.0", "Clustering", scope)
            self.assertNotIn("Lab reference solutions", (root / "README.md").read_text())
            (week / "L1d" / "Compute-solution.jl").write_text("return 42\n")
            builder.write_bundle_readme(root, 1, "week-01.0", "Clustering", scope)
            self.assertIn("Lab reference solutions", (root / "README.md").read_text())


def _week_with_meetings(root: Path, *meetings: str) -> Path:
    week = root / "week-06"
    for name in meetings + ("src",):
        (week / name).mkdir(parents=True)
    (week / "README.md").write_text("# Week 6\n")
    return week


class ReleaseScopeTests(unittest.TestCase):
    def test_patch_number_names_the_last_meeting_included(self):
        with tempfile.TemporaryDirectory() as temporary:
            week = _week_with_meetings(Path(temporary), "L6a", "L6b", "L6c", "L6d")
            manifest = {"cadence": "meeting"}
            first = builder.release_scope(manifest, week, 6, 0)
            self.assertEqual(first["included"], ["L6a"])
            self.assertFalse(first["complete"])
            self.assertEqual(first["title"], "CHEME 5820 - Week 06 (L6a)")
            second = builder.release_scope(manifest, week, 6, 1)
            self.assertEqual(second["included"], ["L6a", "L6b"])
            self.assertEqual(second["label"], "L6a\u2013L6b")
            last = builder.release_scope(manifest, week, 6, 3)
            self.assertTrue(last["complete"])
            self.assertEqual(last["title"], "CHEME 5820 - Week 06")
            fix = builder.release_scope(manifest, week, 6, 5)
            self.assertEqual(fix["included"], ["L6a", "L6b", "L6c", "L6d"])
            self.assertTrue(fix["complete"])

    def test_legacy_manifests_release_the_whole_week(self):
        with tempfile.TemporaryDirectory() as temporary:
            week = _week_with_meetings(Path(temporary), "L5a", "L5b", "L5c", "L5d")
            scope = builder.release_scope({}, week, 5, 0)
            self.assertEqual(scope["included"], ["L5a", "L5b", "L5c", "L5d"])
            self.assertTrue(scope["complete"])
            self.assertEqual(scope["title"], "CHEME 5820 - Week 05")
            with self.assertRaisesRegex(builder.BuildError, "cadence"):
                builder.release_scope({"cadence": "daily"}, week, 5, 0)

    def test_student_paths_must_match_the_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            week = _week_with_meetings(Path(temporary), "L6a", "L6b", "L6c", "L6d")
            scope = builder.release_scope({"cadence": "meeting"}, week, 6, 1)
            builder.validate_scope(["README.md", "L6a", "L6b", "src"], scope)
            with self.assertRaisesRegex(builder.BuildError, "student_paths"):
                builder.validate_scope(["README.md", "L6a", "L6b", "L6c", "L6d", "src"], scope)
            with self.assertRaisesRegex(builder.BuildError, "student_paths"):
                builder.validate_scope(["README.md", "L6a"], scope)
            legacy = builder.release_scope({}, week, 6, 0)
            builder.validate_scope(["README.md", "L6a"], legacy)

    def test_manifest_entries_outside_the_release_are_ignored(self):
        with tempfile.TemporaryDirectory() as temporary:
            week = _week_with_meetings(Path(temporary), "L6a", "L6b", "L6c", "L6d")
            scope = builder.release_scope({"cadence": "meeting"}, week, 6, 0)
            self.assertTrue(builder.in_scope(PurePosixPath("L6a/notebook.ipynb"), scope))
            self.assertFalse(builder.in_scope(PurePosixPath("L6c/data/x.csv"), scope))
            self.assertTrue(builder.in_scope(PurePosixPath("src/Week06Core.jl"), scope))

    def test_repository_manifests_are_consistent_with_their_version(self):
        for manifest_file in sorted((ROOT / "weeks").glob("week-*/release.toml")):
            with self.subTest(manifest=manifest_file.relative_to(ROOT)):
                manifest = tomllib.loads(manifest_file.read_text())
                week = manifest_file.parent
                version = str(manifest.get("version", "")).removesuffix("-prototype")
                match = re.fullmatch(r"(\d+)\.(\d+)", version)
                self.assertIsNotNone(match, f"unparseable version {version!r}")
                scope = builder.release_scope(manifest, week, int(manifest["week"]), int(match.group(2)))
                builder.validate_scope(manifest["student_paths"], scope)


if __name__ == "__main__":
    unittest.main()
