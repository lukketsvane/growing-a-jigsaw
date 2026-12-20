"""Paired initial-placement trials with the list of drawings held fixed."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.inspection import inspect
from scripts.synthetic import BASE, library, save_layout
from seams.competition import Field, draw
from seams.contacts import Placement
from seams.orient import rule
from seams.pack import pack
from seams.potential import Potential
from seams.siting import Value


def setting(name, folder=None, potentials=None, *, require=None):
    def model(location, token, seed):
        filename = f"site-{token}-{seed}.npz"
        if require is not None:
            require(filename)
        return location / filename

    if "+" in name:
        start, action = name.split("+", 1)
        if "+" in action:
            raise ValueError("Supply at most one refinement")
        base = setting(start, folder, require=require)
        net, amount, quality, keep, log, steps, *conditions = action.split("/")
        seed = int(conditions[0]) if conditions else 1441
        if net == "contact":
            from seams.contacts import RefineContacts

            plan = Placement(float(amount), float(quality), float(keep), float(log))
            return (*base, RefineContacts(plan, int(steps)))
        refine = Potential(
            model(potentials, net, seed),
            weight=float(amount),
            quality=float(quality),
            keep=float(keep),
            log=float(log),
            steps=int(steps),
        )
        return (*base, refine)
    if name == "default":
        return None, None
    if name == "care":
        return rule("clear"), Placement(0.65, 0.0, 0.20)
    if name in ("clear", "shared"):
        return rule(name), Placement(1.75, 0.0, 0.26)
    if name.startswith("value/"):
        _, net, weight, quality, norm, edge, *conditions = name.split("/")
        seed = int(conditions[0]) if conditions else 1441
        pressure = Placement(float(edge), 0.0, 0.26) if float(edge) else None
        return Value(
            model(folder, net, seed),
            penalty=float(weight),
            quality=float(quality),
            normalise=float(norm),
        ), pressure
    return rule(name), None


def generate(shapes, domain, n, seed, fixed, steps, cfg):
    return pack(
        shapes,
        domain,
        n,
        seed,
        upright=fixed,
        steps=steps,
        initial=cfg[0],
        placement=cfg[1],
        refine=cfg[2] if len(cfg) > 2 else None,
    )


def design(bank, seed, side):
    rng = np.random.default_rng(seed)
    n = side * side
    kinds = rng.choice([1, 2, 3, 5, n, n])
    selected = rng.choice(len(bank), size=min(kinds, len(bank), n), replace=False)
    span = rng.uniform(19.0, 39.0) * side
    fixed = rng.random() < 0.13
    return [bank[j] for j in selected], sh.box(0.0, 0.0, span, span), n, seed, fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--values", type=Path)
    parser.add_argument("--potentials", type=Path)
    parser.add_argument("--poses", nargs="+", default=["default", "matching", "clear"])
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--steps", type=int, default=88)
    parser.add_argument("--split", choices=["valid", "holdout"], default="valid")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    net = Field(args.weights)
    bank = library(args.split)
    items = [s.split("=", 1) if "=" in s else [s, s] for s in args.poses]
    settings = {name: setting(cfg, args.values, args.potentials) for name, cfg in items}
    if len(settings) != len(items):
        raise ValueError("Duplicate placement labels")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="") as out, threadpool_limits(1):
        for i in range(args.count):
            seed = BASE[args.split] + i
            job = design(bank, seed, args.side)
            ngaps = None
            for key, config in settings.items():
                t = time.perf_counter()
                layout = generate(*job, args.steps, config)
                dt = time.perf_counter() - t
                if ngaps is not None and ngaps != len(layout.openings):
                    raise AssertionError(
                        "The chosen windows changed with the placement"
                    )
                ngaps = len(layout.openings)
                if args.save:
                    save_layout(
                        args.save / f"{key}-{args.split}-{args.side}" / f"{seed}.npz",
                        layout,
                    )
                row = dict(
                    seed=seed,
                    n=job[2],
                    upright=job[4],
                    trial=key,
                    gaps=ngaps,
                    coverage=layout.coverage,
                    placement_s=dt,
                )
                if not args.skip_eval:
                    try:
                        t = time.perf_counter()
                        board = draw(layout, net)
                        row["seconds"] = time.perf_counter() - t
                        row.update(inspect(board, slides=False))
                    except (ValueError, sh.errors.GEOSException) as exc:
                        row["error"] = str(exc)
                out.write(
                    json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                )
            out.flush()
            if (i + 1) % 4 == 0 or i + 1 == args.count:
                print(i + 1, flush=True)


if __name__ == "__main__":
    main()
