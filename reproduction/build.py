"""Build the single self-contained PDF from clean sources using pdfLaTeX."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
DOCUMENTS = ("main",)
BAD_LOG = re.compile(
    r"undefined references|undefined citations|(?:Reference|Citation) .+ undefined|"
    r"multiply defined|multiply-defined|LABELS NOT IMPORTED|"
    r"destination with the same identifier|has been referenced but does not exist|"
    r"Rerun to get|Label\(s\) may have changed|Missing character:|Overfull \\[hv]box",
    re.IGNORECASE,
)


def build(out):
    env = os.environ.copy()
    env["TEXINPUTS"] = os.pathsep.join((".", str(ROOT), env.get("TEXINPUTS", "")))
    with tempfile.TemporaryDirectory(prefix="jns-two-impacts-") as temp:
        work = Path(temp)
        previous = None
        for cycle in range(1, 7):
            for name in DOCUMENTS:
                command = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                           "-halt-on-error", "-file-line-error", str(ROOT / f"{name}.tex")]
                run = subprocess.run(command, cwd=work, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
                if run.returncode:
                    raise SystemExit(run.stdout[-6000:])
            state = [(work / f"{name}.{ext}").read_bytes()
                     for name in DOCUMENTS for ext in ("aux", "out")]
            if state == previous:
                break
            previous = state
        else:
            raise SystemExit("Document labels did not stabilize.")
        for name in DOCUMENTS:
            log = (work / f"{name}.log").read_text(errors="replace")
            warnings = [line for line in log.splitlines() if BAD_LOG.search(line)]
            if warnings:
                raise SystemExit(f"{name}.log\n" + "\n".join(warnings))
        out.mkdir(exist_ok=True, parents=True)
        for name in DOCUMENTS:
            with tempfile.NamedTemporaryFile(dir=out, suffix=".pdf", delete=False) as handle:
                dest = Path(handle.name)
            try:
                shutil.copyfile(work / f"{name}.pdf", dest)
                dest.chmod(0o644)
                dest.replace(out / f"{name}.pdf")
            finally:
                dest.unlink(missing_ok=True)
        print(f"Built main.pdf in {out} ({cycle} cycles, stable references).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="output directory (default: beside the sources)")
    build(parser.parse_args().out.resolve())
