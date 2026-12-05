import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


parser = argparse.ArgumentParser()
parser.add_argument("cpprequests", type=Path, nargs="?")
parser.add_argument("--pinned", action="store_true")
args = parser.parse_args()
if not args.pinned and args.cpprequests is None:
    parser.error("a local cpprequests checkout is required for the offline matrix")

source = Path(__file__).resolve().parents[2]
fixture = Path(__file__).resolve().parent


def run(*command, expected_error=None, cwd=None):
    completed = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    if expected_error:
        if completed.returncode == 0 or expected_error not in completed.stdout:
            raise RuntimeError(completed.stdout)
    elif completed.returncode:
        raise RuntimeError(completed.stdout)


with TemporaryDirectory() as directory:
    root = Path(directory)
    modes = [("pinned", None)]
    package_args = []
    if not args.pinned:
        cpprequests = args.cpprequests.resolve()
        package_build = root / "build"
        package = root / "prefix"
        run("cmake", "-S", cpprequests, "-B", package_build,
            "-DCPPREQUESTS_ENABLE_POCO=OFF",
            "-DCPPREQUESTS_BUILD_TESTS=OFF", "-DCPPREQUESTS_BUILD_EXAMPLES=OFF",
            "-DCPPREQUESTS_ENABLE_SANITIZERS=OFF")
        run("cmake", "--build", package_build, "--parallel", "2")
        run("cmake", "--install", package_build, "--prefix", package)
        package_args = [f"-DCMAKE_PREFIX_PATH={package}",
                        f"-DCPPREQUESTS_SOURCE={cpprequests}"]
        modes = [
            ("existing", None),
            ("source", None),
            ("package", None),
            ("declaration", None),
            ("override", None),
            ("invalid", "must point to a cpprequests checkout"),
            ("wrong-source", "did not provide cpprequests::cpprequests"),
            ("find-disabled", "Unable to resolve cpprequests"),
            ("missing", "Unable to resolve cpprequests"),
        ]
    for mode, error in modes:
        build = root / mode
        run("cmake", "-S", fixture, "-B", build,
            f"-DSCENARIO={mode}", f"-DOPENAI_CPP_SOURCE={source}",
            *package_args, expected_error=error)
        if error is None:
            run("cmake", "--build", build, "--config", "Release", "--parallel", "2")
            run("ctest", "-C", "Release", "--output-on-failure", cwd=build)
        print(f"PASS {mode}", flush=True)
