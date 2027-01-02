"""A1 producer controls. No downloads, mounts, privilege or mock positive ioctls."""

import hashlib
import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

BASE = Path(__file__).resolve().parent
TOOL = BASE / "m13_sealed_sdk_qualify.py"
NAMES = "clang lld crt1.o crti.o crtbeginT.o libgcc.a libgcc_eh.a libc.a crtend.o crtn.o".split()
TAG = "76caf4176cd7877ad5952737d56da6f515ee4602"
COMMIT = "3b5b5c1ec4a3095ab096dd780e84d7ab81f3d7ff"


class ProducerTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(TOOL.is_file(), "missing sealed SDK producer")
        spec = importlib.util.spec_from_file_location("producer", TOOL)
        self.p = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.p)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def tag(self):
        return {
            "tag": "llvmorg-18.1.8",
            "sha": TAG,
            "object": {"type": "commit", "sha": COMMIT},
            "verification": {"verified": True, "reason": "valid"},
        }

    def test_authenticated_annotated_tag_and_peeled_commit(self):
        self.p.verify_tag(self.tag(), TAG, COMMIT)
        for remote_tag, local_tag, commit, signature, typ in [
            ("0" * 40, TAG, COMMIT, True, "commit"),
            (TAG, "0" * 40, COMMIT, True, "commit"),
            (TAG, TAG, "0" * 40, True, "commit"),
            (TAG, TAG, COMMIT, False, "commit"),
            (TAG, TAG, COMMIT, True, "tag"),
        ]:
            with self.subTest(local=local_tag, commit=commit, signature=signature, typ=typ):
                receipt = self.tag()
                receipt["sha"] = remote_tag
                receipt["verification"]["verified"] = signature
                receipt["object"]["type"] = typ
                with self.assertRaisesRegex(self.p.Rejected, "provenance"):
                    self.p.verify_tag(receipt, local_tag, commit)
        bad = self.tag()
        bad["object"]["sha"] = "0" * 40
        with self.assertRaisesRegex(self.p.Rejected, "provenance"):
            self.p.verify_tag(bad, TAG, COMMIT)

    def test_canonical_finite_lock(self):
        rows = [(n, i + 1, bytes([i]) * 32) for i, n in enumerate(NAMES)]
        header = b"noesis-sealed-llvm-v1\ntarget x86_64-pc-linux-gnu\ncpu x86-64\n"
        expected = header + b"".join(
            f"role {n} {size} sha256 {digest.hex()}\n".encode() for n, size, digest in rows
        )
        self.assertEqual(self.p.lock_bytes(rows), expected)
        for bad in (
            rows[:-1],
            rows + [rows[0]],
            rows[::-1],
            [("../clang", 1, bytes(32)), *rows[1:]],
            [("clang", 0, bytes(32)), *rows[1:]],
            [("clang", 1, bytes(31)), *rows[1:]],
        ):
            with self.assertRaisesRegex(self.p.Rejected, "manifest"):
                self.p.lock_bytes(bad)

    def test_capacity_includes_merkle_reserve_and_host_and_inodes(self):
        roles = [20689048] * 10
        need = self.p.required_volume(roles)
        self.assertGreater(need, sum(roles) + 128 * 1024**2)
        self.assertLess(need, 2 * 1024**3)
        self.p.capacity(roles, need, 138, need + 256 * 1024**2)
        for args in (
            (need - 1, 138, 2**40),
            (need, 137, 2**40),
            (need, 138, need),
            (2**40, 100, 2**40),
        ):
            with self.assertRaisesRegex(self.p.Rejected, "capacity"):
                self.p.capacity(roles, *args)
        with self.assertRaisesRegex(self.p.Rejected, "capacity"):
            self.p.capacity([2**31] * 10, 2**40, 10000, 2**40)

    def inspect(self, name, path):
        with self.p.read_regular(path) as f:
            self.p.inspect_role(name, f)

    def test_real_static_x64_not_dynamic_wrong_arch_or_wrapper(self):
        c = self.root / "test.c"
        c.write_text("int main(void){return 17;}\n")
        exe = self.root / "tool"
        subprocess.run(["cc", "-static", "-no-pie", c, "-o", exe], check=True)
        self.inspect("clang", exe)
        data = bytearray(exe.read_bytes())
        interp = bytearray(data)
        offset = struct.unpack_from("<Q", interp, 32)[0]
        struct.pack_into("<I", interp, offset, 3)
        bad = self.root / "interp"
        bad.write_bytes(interp)
        with self.assertRaisesRegex(self.p.Rejected, "ELF"):
            self.inspect("clang", bad)
        struct.pack_into("<H", data, 18, 183)
        exe.write_bytes(data)
        for path in (exe, Path(sys.executable).resolve(), c):
            with self.assertRaisesRegex(self.p.Rejected, "ELF"):
                self.inspect("lld", path)

    def test_regular_role_no_thin_archive_symlink_alias_or_special(self):
        archive = self.root / "lib.a"
        obj = self.root / "example.o"
        subprocess.run(["cc", "-x", "c", "-c", "-", "-o", obj], input=b"int x;", check=True)
        subprocess.run(["ar", "rcs", archive, obj], check=True)
        self.inspect("libc.a", archive)
        self.inspect("crt1.o", obj)
        thin = self.root / "thin.a"
        subprocess.run(["ar", "rcsT", thin, obj], check=True)
        with self.assertRaisesRegex(self.p.Rejected, "archive"):
            self.inspect("libc.a", thin)
        sym = self.root / "sym"
        sym.symlink_to(archive)
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        alias = self.root / "alias"
        os.link(obj, alias)
        for path in (sym, fifo, alias):
            with self.assertRaisesRegex(self.p.Rejected, "regular"):
                self.inspect("libc.a", path)

    def test_independent_verity_sha256_descriptor(self):
        b = b"known A" + bytes(9000)
        leaves = [
            hashlib.sha256(b[k : k + 4096].ljust(4096, b"\0")).digest() for k in (0, 4096, 8192)
        ]
        root = hashlib.sha256(b"".join(leaves).ljust(4096, b"\0")).digest()
        descriptor = (
            bytes([1, 1, 12, 0, 0, 0, 0, 0]) + len(b).to_bytes(8, "little") + root + bytes(208)
        )
        f = self.root / "fixture"
        f.write_bytes(b)
        with f.open("rb") as handle:
            self.assertEqual(self.p.descriptor_digest(handle), hashlib.sha256(descriptor).digest())

    def test_unsealed_fd_is_not_an_immutable_role(self):
        f = self.root / "plain"
        f.write_bytes(b"not an enrolled role")
        with f.open("rb") as handle, self.assertRaisesRegex(self.p.Rejected, "verity"):
            self.p.measure(handle.fileno())

    def test_unreviewed_provider_abi_is_not_success(self):
        for abi in (0, 3, 9, 99):
            with self.assertRaisesRegex(self.p.Rejected, "provider"):
                self.p.review_abi(abi)
        for abi in (4, 5, 6, 7, 8):
            self.p.review_abi(abi)

    def test_disposable_entrypoint_refuses_ordinary_host_before_mount(self):
        cmd = ["bash", str(BASE / "test_m13_sealed_profile.sh"), "--disposable-ci"]
        cp = subprocess.run(cmd, env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("BLOCKED: disposable", cp.stderr)

    def test_existing_sdk_needs_independent_canonical_pin_before_scratch(self):
        cp = subprocess.run(
            [
                "bash",
                str(BASE / "test_m13_sealed_profile.sh"),
                "--existing-sdk",
                "bad:" + str(self.root / "sdk"),
                str(self.root),
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("BLOCKED: manifest", cp.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_no_privileged_setup_on_dispatch_or_rerun(self):
        safe_bin = self.root / "bin"
        safe_bin.mkdir()
        for tool in ("dirname", "id"):
            (safe_bin / tool).symlink_to("/usr/bin/" + tool)
        for event, attempt in (("workflow_dispatch", "1"), ("push", "2")):
            env = dict(
                PATH=str(safe_bin),
                NOESIS_M13_DISPOSABLE="1",
                GITHUB_ACTIONS="true",
                RUNNER_ENVIRONMENT="github-hosted",
                RUNNER_OS="Linux",
                RUNNER_ARCH="X64",
                ImageOS="ubuntu24",
                GITHUB_REPOSITORY="nightwhite/noesis",
                GITHUB_REF="refs/heads/dot/131-pra-ci-1",
                GITHUB_EVENT_NAME=event,
                GITHUB_RUN_ATTEMPT=attempt,
            )
            cp = subprocess.run(
                ["/bin/bash", str(BASE / "test_m13_sealed_profile.sh"), "--disposable-ci"],
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("BLOCKED: disposable", cp.stderr)

    def test_issuer_rejects_same_size_substituted_source_before_verity(self):
        source = self.root / "role"
        source.write_bytes(b"BBBB")
        expected = hashlib.sha256(b"AAAA").hexdigest()
        with self.assertRaisesRegex(self.p.Rejected, "provenance"):
            self.p.seal(source, self.root / "sealed", 0o444, expected_sha256=expected)

    def test_enrollment_has_write_permission_but_no_writable_handle(self):
        # Inject only a negative stop before the ioctl, not a mock positive. The real
        # unprivileged enrollment and final readonly modes are tested on qualified CI.
        source = self.root / "input"
        source.write_bytes(b"abc")

        def blocked(f, expected):
            self.assertFalse(f.writable())
            self.assertEqual(os.fstat(f.fileno()).st_mode & 0o200, 0o200)
            raise self.p.Rejected("verity: injected negative stop")

        with (
            mock.patch.object(self.p, "enable", blocked),
            self.assertRaisesRegex(self.p.Rejected, "negative stop"),
        ):
            self.p.seal(source, self.root / "stage", 0o444)

    def test_package_pin_is_independent_of_current_runner(self):
        # The Nov 29 image-date archive was Canonical-signed. A newer package, even
        # if separately signed by Canonical, is not the selected recipe.
        revision = "2.39-0ubuntu8.12"
        pin = self.p.package_pin("libc6-dev:amd64", revision)
        self.assertTrue(pin["sha256"].startswith("d81dd6dc9d51"))
        for name, rev in [
            ("libc6-dev:amd64", revision + ".1"),
            ("libc6-dev:arm64", revision),
            ("unknown-package", revision),
        ]:
            with self.assertRaisesRegex(self.p.Rejected, "provenance"):
                self.p.package_pin(name, rev)
        f = self.root / "wrong.deb"
        f.write_bytes(b"different bytes")
        with self.assertRaisesRegex(self.p.Rejected, "provenance"):
            self.p.verify_package_bytes(f, pin)

    def test_provision_local_refuses_nonempty_or_overlapping_destinations_before_work(self):
        sdk = self.root / "sdk"
        sdk.mkdir(mode=0o700)
        receipt = self.root / "receipt"
        receipt.mkdir(mode=0o700)
        sentinel = sdk / "owned-file"
        sentinel.write_bytes(b"preserve")
        for a, b in [(sdk, receipt), (receipt, receipt)]:
            cp = subprocess.run(
                [
                    "bash",
                    str(BASE / "test_m13_sealed_profile.sh"),
                    "--provision-local",
                    str(a),
                    str(b),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("BLOCKED: provisioning", cp.stderr)
        self.assertEqual(sentinel.read_bytes(), b"preserve")
        self.assertEqual(list(receipt.iterdir()), [])

    def test_operator_publication_never_derives_authority_from_sdk_local_lock(self):
        candidate = self.root / "candidate"
        candidate.mkdir()
        (candidate / "profile.lock").write_bytes(b"substituted")
        receipts = self.root / "receipts"
        receipts.mkdir()
        trusted = self.root / "producer.lock"
        trusted.write_bytes(b"approved")
        destination = self.root / "qualified"
        with self.assertRaisesRegex(self.p.Rejected, "provisioning"):
            self.p.publish_files(candidate, destination, trusted, "a" * 64, receipts)
        self.assertFalse(destination.exists())
        self.assertEqual(list(receipts.iterdir()), [])
        (candidate / "profile.lock").write_bytes(b"approved")
        self.p.publish_files(candidate, destination, trusted, "a" * 64, receipts)
        self.assertEqual((receipts / "qualified.pin").read_text(), "a" * 64 + "\n")
        self.assertEqual((receipts / "operator.lock").read_bytes(), b"approved")
        self.assertFalse((destination / "qualified.pin").exists())


if __name__ == "__main__":
    unittest.main()
