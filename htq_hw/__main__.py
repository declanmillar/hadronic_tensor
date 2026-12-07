"""Command line: ``python -m htq_hw <audit|embed|report> [options]``.

  audit     logical circuit statistics (no transpilation)
  embed     choose and validate an embedding on a target
  report    offline transpile table (prep, gadget, step, n-step blocks) per
            target x basis, with the physics/mirror skeleton assertion
  plan      campaign manifest + shot plan (per-slice table, minutes at 250 us / 4 ms)
  ideal     noiseless ideal grids per insertion family (hw_cal_grids key set)
  check     submission-path validation: ISA circuits mapped back to the logical
            register vs the ideal grids (Aer statevector / MPS)
  rehearse  sample the ISA pubs in Aer (optional Pauli-trajectory noise) -> bits
            -> analyze -> slice files
  submit    build + submit the campaign (local testing mode unless --real)
  fetch     job result -> bits npz;  analyze  bits -> slice npz files
  bundle    zip the package with cards, requirements, audit and report

Targets: fake:boston | fake:kingston | fake:fez | fake:nighthawk | fake:miami
| grid:RxC | heavyhex:d | <real IBM backend name>.  Nothing is ever
submitted; real names only resolve a Target for transpilation.
"""

import argparse
import json
import math
import os
import pathlib
import sys
import time

from . import CENTER, DEFAULT_CARD, DT, MIRROR_EPS, NS, __version__, check_versions
from .campaign import DT_HALF_TIMES as CP_DT_HALF_TIMES, ESTIMATE_WAIT_SECONDS
from . import circuits as C
from . import target as T
from .model import Lattice

_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:6.1f}s] {msg}", flush=True)


def _center_for(card, ns):
    return card["center"] if ns == card["ns"] else ns // 2 - 1


def cmd_audit(args):
    card = C.load_card(args.card)
    lat = Lattice(args.ns)
    center = _center_for(card, args.ns)
    print(f"htq_hw {__version__}  card {card['name']}  Ns={lat.ns}  qubits {lat.n_qubits}+1 "
          f"ancilla  center site {center} (qubit {lat.site_qubit(center)})  "
          f"couplings {card['couplings']}  vacuum {C.card_n_layers(card)} layers, link_ref "
          f"'{C.card_link_ref(card)}'  dt {DT}  mirror eps {MIRROR_EPS}")
    prep = C.prep_circuit(card, lat.ns, center)
    print(f"prep    : {dict(prep.count_ops())}  2q {T.count_2q(prep)}  depth {prep.depth()}")
    from qiskit.circuit import Parameter
    step = C.trotter_block(lat, 1, Parameter("t"), *C.card_couplings(card))
    print(f"step    : {dict(step.count_ops())}  2q {T.count_2q(step)}")
    for kind in ("J0", "J1a", "J1b"):
        for acc in ("ring", "ladder"):
            g = C.insertion_gadget(lat, kind, center, acc)
            print(f"gadget {kind:3} {acc:6}: {dict(g.count_ops())}  coeff {C.GADGET_COEFF[kind]}"
                  f"{' * eta' if kind != 'J0' else ''}")
    for basis in C.BASES:
        m = C.basis_map(lat, basis)
        print(f"basis {basis:3}: matter {[m[q] for q in lat.matter_qubits[:4]]}... "
              f"links {[m[q] for q in lat.link_qubits[:2]]}...")


def cmd_embed(args):
    card = C.load_card(args.card)
    center = _center_for(card, args.ns)
    basis = getattr(args, "basis", "cz")
    for spec in args.targets:
        be = T.resolve_backend(spec, fractional=(basis == "rzz"))
        g, _ = T.operational_graph(be, exclude_qubits=_excluded_qubits(args),
                                   exclude_edges=_excluded_edges(args), basis=basis,
                                   log=log, **_error_cuts(args))
        print(f"{spec}: {be.num_qubits} qubits, {g.n_edges} edges, "
              f"grid {T.grid_coordinates(g)[:2] if T.grid_coordinates(g) else None}")
        emb = T.choose_embedding(be, args.ns, center, mode=args.mode, log=log,
                                 allow_transpiler=getattr(args, "allow_transpiler", False),
                                 graph=g, basis=basis, min_core_t2_us=_core_t2(args), packet=_packet(args))
        emb.validate(g)
        info = {k: v for k, v in emb.info.items() if k != "cycle"}
        print(f"  {emb.summary()}  info {info}")
        print(f"  layout: {emb.layout}")


def cmd_report(args):
    card = C.load_card(args.card)
    filters = dict(exclude_qubits=_excluded_qubits(args), exclude_edges=_excluded_edges(args),
                   **_error_cuts(args))
    allow_transpiler = getattr(args, "allow_transpiler", False)
    rows = T.report(args.targets, ns=args.ns, steps=tuple(args.steps), bases=tuple(args.basis),
                    mode=args.mode, gadgets=tuple(args.gadget), card=card,
                    cache_dir=args.cache, seed=args.seed, log=log,
                    allow_transpiler=allow_transpiler, min_t2_us=_core_t2(args), packet=_packet(args),
                    **filters)
    print()
    print(T.format_table(rows))
    for spec in args.targets:
        for basis in args.basis:
            be = T.resolve_backend(spec, fractional=(basis == "rzz"))
            if T.is_real_backend(be):
                lat = Lattice(args.ns)
                graph, _ = T.operational_graph(be, basis=basis, log=log, **filters)
                emb = T.choose_embedding(be, args.ns, _center_for(card, args.ns), mode=args.mode,
                                         allow_transpiler=allow_transpiler, graph=graph, basis=basis,
                                         min_core_t2_us=_core_t2(args), packet=_packet(args))
                b = T.transpile_bundle(be, lat, card, emb, (max(args.steps),), basis, "J0", args.seed, args.cache)
                full = C.readout_layer(b.base.compose(b.blocks[max(args.steps)]["physics"]), lat,
                                       b.blocks[max(args.steps)]["layout"], "Z")
                pst = T.per_shot_time(be, full)
                print(f"{spec} [{basis}]: estimated per-shot time (deepest pub, readout + reset + overhead) = "
                      f"{pst['total_s'] * 1e6:.0f} us; use --rep-time {pst['total_s']:.6f} to budget at this estimate")
            elif getattr(be, "_htq_standin_for", None):
                print(f"{spec} [{basis}]: {be._htq_standin_for} not visible, counts above are for the stand-in {T.backend_label(be)}; "
                      f"per-shot time assumed {250e-6 * 1e6:.0f} us until measured")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1, default=str)
        print(f"rows written to {args.json}")


def _ideal_template(args):
    """Default to the grids as they are actually installed in the cards.
    With --preset the {card} placeholder is left for the per-card fill, since
    a composed campaign spans several cards."""
    if args.ideal:
        return args.ideal
    tpl = str(C.CARD_DIR / "{card}" / "ideal_{family}.npz")
    if getattr(args, "preset", None):
        return tpl
    return tpl.replace("{card}", args.card)


def _items(value) -> list:
    """A comma-separated option string, or an already split list, -> items."""
    if not value:
        return []
    if isinstance(value, str):
        value = value.split(",")
    return [str(x).strip() for x in value if str(x).strip()]


def _excluded_qubits(args) -> tuple:
    return tuple(int(q) for q in _items(getattr(args, "exclude_qubits", None)))


def _error_cuts(args) -> dict:
    """--max-readout-error / --max-2q-error -> operational_graph keywords."""
    out = {}
    if getattr(args, "max_readout_error", None) is not None:
        out["max_readout_error"] = float(args.max_readout_error)
    if getattr(args, "max_2q_error", None) is not None:
        out["max_2q_error"] = float(args.max_2q_error)
    return out


def _core_t2(args):
    """--min-t2 US -> choose_embedding(min_core_t2_us=US), or None."""
    v = getattr(args, "min_t2", None)
    return None if v is None else float(v)


def _packet(args):
    """--packet LO-HI [--packet-min-t2 US --packet-max-2q-error P
    --packet-max-readout-error P] -> T.PacketPolicy, or None."""
    v = getattr(args, "packet", None)
    floors = {k: getattr(args, a, None) for k, a in (("min_t2_us", "packet_min_t2"),
                                                     ("max_2q_error", "packet_max_2q_error"),
                                                     ("max_readout_error", "packet_max_readout_error"))}
    if v is None:
        if any(x is not None for x in floors.values()):
            raise SystemExit("--packet-min-t2 / --packet-max-2q-error / --packet-max-readout-error "
                             "need --packet LO-HI")
        return None
    return T.PacketPolicy.parse(v, **{k: x for k, x in floors.items() if x is not None})


def _twirl_gates(args) -> bool | None:
    """--twirl-gates auto/on/off -> None/True/False for campaign.gate_twirling."""
    value = getattr(args, "twirl_gates", "auto")
    return None if value in (None, "auto") else value == "on"


def _excluded_edges(args) -> tuple:
    """'U-V' items -> (u, v) pairs."""
    out = []
    for e in _items(getattr(args, "exclude_edges", None)):
        u, v = e.split("-")
        out.append((int(u), int(v)))
    return tuple(out)


def _setup(args, basis=None, require_real=False):
    from . import campaign as CP
    card = C.load_card(args.card)
    lat = Lattice(args.ns)
    center = _center_for(card, args.ns)
    fractional = (basis or args.basis) == "rzz"
    # refuse offline substitutions before any (expensive) transpiling happens
    be = T.resolve_backend(args.target, fractional=fractional, allow_standin=not require_real)
    if require_real:
        T.require_real_backend(be, args.target, fractional=fractional)
    if getattr(be, "_htq_standin_for", None):
        log(f"{be._htq_standin_for} not visible ({be._htq_standin_reason}); using {T.backend_label(be)}")
    gauss_sites = None
    if getattr(args, "preset", None) and "gauss-midcircuit" in args.preset:
        from .gauss import gauss_ancilla_sites
        gauss_sites = gauss_ancilla_sites(lat, center)
    # the search starts from the operational graph, never the pristine map:
    # what the backend marks dead plus what the caller excludes
    run_basis = basis or args.basis
    graph, greport = T.operational_graph(be, exclude_qubits=_excluded_qubits(args),
                                         exclude_edges=_excluded_edges(args), log=log,
                                         basis=run_basis, **_error_cuts(args))
    if greport["dropped_qubits"] or greport["dropped_edges"]:
        log(f"embedding avoids {len(greport['dropped_qubits'])} qubit(s) and "
            f"{len(greport['dropped_edges'])} coupler(s): {greport['reasons']}")
    emb = T.choose_embedding(be, args.ns, center, mode=args.mode, log=log, gauss_sites=gauss_sites,
                             graph=graph, allow_transpiler=getattr(args, "allow_transpiler", False),
                             basis=run_basis, min_core_t2_us=_core_t2(args), packet=_packet(args))
    if emb.info.get("core_t2_us"):
        log(f"Hadamard-test core T2: {T._core_summary(emb.info['core_t2_us'])}")
    if emb.info.get("packet"):
        log(f"packet region: {T._packet_summary(emb.info['packet'])}")
    if getattr(args, "preset", None):
        specs = CP.compose_presets(args.preset)
        card = CP.load_cards(specs, None)       # {name: card} for the composed campaign
    else:
        specs = CP.manifest(times=args.times or CP.DEFAULT_TIMES, j1_mirrors=args.j1_mirrors,
                            dither=args.dither, im=args.im, dt_half=args.dt_half,
                            dt_half_times=tuple(args.dt_half_times))
    return card, lat, center, be, emb, specs


def _plan(args, specs, info, be, pubs):
    from . import campaign as CP
    n2q = {n: info[n]["n2q"] for n in pubs}
    rep = args.rep_time
    if rep is None:
        rep = 250e-6
        if T.is_real_backend(be):
            deepest = max(pubs, key=lambda n: info[n]["n2q"])
            pst = T.per_shot_time(be, pubs[deepest])
            print(f"estimated per-shot time on {T.backend_label(be)} (deepest pub {deepest}): circuit "
                  f"{pst['circuit_us']} us + reset {pst['reset_us']} us + assumed overhead "
                  f"{pst['overhead_us']} us = {pst['total_s'] * 1e6:.0f} us; "
                  "using this estimate because --rep-time was omitted")
            rep = pst["total_s"]
    budget = args.budget if args.budget is not None else (180.0 if getattr(args, "preset", None) else 36.0)
    return CP.shots_plan(specs, n2q, budget, rep, mirror_floor=args.mirror_floor,
                         weighting=args.weighting, shots_per_pub=args.shots_per_pub), rep


def cmd_plan(args):
    from . import campaign as CP
    card, lat, center, be, emb, specs = _setup(args)
    print(CP.manifest_summary(specs))
    pubs, info, _ = CP.build_pub_circuits(be, lat, card, emb, specs, args.basis, cache_dir=args.cache, log=log)
    plan, rep = _plan(args, specs, info, be, pubs)
    n2q = {n: info[n]["n2q"] for n in pubs}
    print(CP.format_plan(plan))
    if getattr(args, "preset", None):
        print(CP.preset_table(specs, plan["shots"], rep))
    jobs = CP.group_jobs(specs, args.max_pubs)
    print(f"{len(jobs)} jobs: sizes {[len(j) for j in jobs]}")
    for j in jobs[:3]:
        print("  ", j)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"specs": CP.spec_dicts(specs), "shots": plan["shots"], "kappa": plan["kappa"],
                       "rows": plan["rows"], "jobs": jobs, "n2q": n2q}, f, indent=1)
        print(f"plan written to {args.json}")


def cmd_ideal(args):
    from . import sim as S
    card = C.load_card(args.card)
    center = _center_for(card, args.ns)
    times = [0.0] + list(args.times or __import__("htq_hw.campaign", fromlist=["x"]).DEFAULT_TIMES)
    fams = args.families
    paths = S.write_ideal_grids(card, args.ns, center, fams, times, _ideal_template(args), mirror=args.mirror,
                                cap=args.cap, trunc=args.trunc, threads=args.threads, cache_dir=args.cache, log=log)
    print(paths)
    if args.append_to:
        import datetime
        for fam in fams:
            target = args.append_to.format(family=fam)
            r = S.append_ideal_rows(target, paths[fam])
            print(f"{target}: added rows at {r['added']} (overlap max |diff| {r['overlap_max_diff']:.2e}); "
                  f"times now {r['times']}")
            prov = os.path.join(os.path.dirname(target), "grids_provenance.json")
            if os.path.exists(prov):
                with open(prov) as f:
                    pj = json.load(f)
                entry = pj.setdefault("families", {}).setdefault(fam, {})
                entry.setdefault("appended", []).append({
                    "times": r["added"], "source": paths[fam], "pipeline": "htq_hw ideal (sim.ideal_grid)",
                    "overlap_max_diff": r["overlap_max_diff"],
                    "when": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
                entry["times"] = r["times"]
                with open(prov, "w") as f:
                    json.dump(pj, f, indent=1)


def cmd_check(args):
    from . import sim as S
    card, lat, center, be, emb, specs = _setup(args)
    times = [0.0] + list(args.times or (0.5, 1.0))
    t0 = time.time()
    try:
        res = S.check(be, lat, card, emb, _ideal_template(args), times, args.families, args.basis,
                      args.tol, args.cap, args.threads, args.cache, log=log,
                      specs=specs if getattr(args, "preset", None) else None)
    finally:
        print(f"\nper-family / per-readout worst |diff| ({time.time() - t0:.0f}s):")
        for tag, groups in S.LAST_GROUPS.items():
            print(f"  {tag:22} " + "  ".join(f"{g}: {v:.2e}" for g, (v, k) in groups.items()))
    worst = max(res.values())
    print(f"worst |diff| {worst:.2e} over {len(res)} circuits")
    if getattr(args, "record", None):
        from . import record as R
        status = R.PASS if worst <= args.tol else R.FAIL
        path = R.write_record(args.record, "check", {
            "target": R.backend_stamp(be), "ns": args.ns, "basis": args.basis, "times": times,
            "tol": args.tol, "worst": worst, "n_circuits": len(res),
            "results": {"/".join(map(str, k)): v for k, v in res.items()},
            "groups": {t: {g: v for g, (v, _k) in gr.items()} for t, gr in S.LAST_GROUPS.items()},
        }, status)
        print(f"record: {path}")


def cmd_rehearse(args):
    from . import campaign as CP, sim as S
    card, lat, center, be, emb, specs = _setup(args)
    pubs, info, _ = CP.build_pub_circuits(be, lat, card, emb, specs, args.basis, cache_dir=args.cache, log=log)
    plan, _rep = _plan(args, specs, info, be, pubs)
    shots = {n: max(16, int(v * args.shots_scale)) for n, v in plan["shots"].items()}
    if args.shots:
        shots = {n: int(args.shots) for n in shots}
    noise = tuple(args.noise) if args.noise else None
    out = S.rehearse(be, lat, card, emb, specs, shots, _ideal_template(args), args.out, args.basis, noise,
                     args.seed, args.cap, args.threads, args.cache, n_traj=args.n_traj, log=log,
                     wing_surrogate=args.wing_surrogate)
    print(f"bits {out['bits']}\nmeta {out['meta']}\n{len(out['slices'])} slices under {args.out}")
    if getattr(args, "record", None):
        import numpy as _np
        from . import record as R
        rows = {}
        for key, path in out["slices"].items():
            z = _np.load(path, allow_pickle=True)
            rows["/".join(str(x) for x in (key if isinstance(key, tuple) else (key,)))] = {
                "kappa_center": float(z["kappa_v"][0][center]),
                "masked": int(z["mask"][0].sum()), "nshot": int(z["nshot"]), "path": path}
        path = R.write_record(args.record, "rehearse", {
            "target": R.backend_stamp(be), "ns": args.ns, "basis": args.basis,
            "noise": list(noise) if noise else None, "seed": args.seed,
            "shots": {"total": int(sum(shots.values())), "n_pubs": len(shots)},
            "bits": out["bits"], "meta": out["meta"], "slices": rows}, R.PASS)
        print(f"record: {path}")


def _require_layout(path, be, lat, emb, basis):
    """Check a newly selected layout against a successful full live acceptance.

    This checks the backend, lattice, basis and complete embedding only; it
    neither replaces the selected layout nor validates other run options.
    WARN records with no failed checks are successful, as for acceptance CLI.
    """
    from . import acceptance as AC
    from . import record as R

    def refuse(reason):
        raise SystemExit(f"required layout from {path}: {reason}; refusing submission")

    try:
        rec = R.load_record(path)
    except (OSError, ValueError) as exc:
        refuse(f"cannot read acceptance record ({exc})")
    if not isinstance(rec, dict) or rec.get("kind") != "acceptance" or rec.get("level") != "full":
        refuse("a full acceptance record is required")
    if rec.get("status") not in (R.PASS, R.WARN) or rec.get("failures") != []:
        refuse("acceptance did not succeed")
    steps = rec.get("steps")
    if (not isinstance(steps, list)
            or any(not isinstance(s, dict) or s.get("status") not in (R.PASS, R.WARN)
                   for s in steps)
            or not set(AC.STEPS_FULL).issubset({s["name"].split(":", 1)[0] for s in steps
                                              if isinstance(s.get("name"), str)})):
        refuse("successful full acceptance checks are missing")
    target = rec.get("target")
    if (not isinstance(target, dict) or target.get("is_real") is not True
            or not T.is_real_backend(be)):
        refuse("acceptance and submission must use a live backend")
    if target.get("name") != be.name:
        refuse(f"backend differs ({target.get('name')!r} versus {be.name!r})")
    if type(rec.get("ns")) is not int or rec["ns"] != lat.ns or rec.get("basis") != basis:
        refuse("Ns or basis differs from acceptance")
    embedding = rec.get("embedding")
    if not isinstance(embedding, dict):
        refuse("acceptance has no embedding")
    expected = embedding.get("layout")
    if (not isinstance(expected, list) or len(expected) < 2 * lat.ns + 1
            or any(type(q) is not int or q < 0 for q in expected)
            or len(set(expected)) != len(expected)):
        refuse("acceptance has no valid explicit layout")
    if (emb.layout is None or embedding.get("kind") != emb.kind
            or expected != list(emb.layout)):
        refuse("selected embedding differs from acceptance; rerun acceptance for both variants")
    log(f"required layout matches {path} (full acceptance {rec['status']})")


def cmd_submit(args):
    from . import campaign as CP
    card, lat, center, be, emb, specs = _setup(args, require_real=args.real)
    if getattr(args, "require_layout", None):
        _require_layout(args.require_layout, be, lat, emb, args.basis)
    pubs, info, _ = CP.build_pub_circuits(be, lat, card, emb, specs, args.basis, cache_dir=args.cache, log=log)
    plan, _rep = _plan(args, specs, info, be, pubs)
    shots = {n: max(16, int(v * args.shots_scale)) for n, v in plan["shots"].items()}
    jobs = CP.group_jobs(specs, args.max_pubs)
    if args.only_jobs:
        jobs = [jobs[i] for i in args.only_jobs]
    service = None
    mode = be
    if args.real:
        if args.target.startswith(("fake:", "grid:", "heavyhex:")):
            raise SystemExit("--real needs a real backend name as --target")
        stamp = T.require_real_backend(be, args.target, fractional=(args.basis == "rzz"))
        if args.confirm != be.name:
            raise SystemExit(
                f"--real spends the allocation: confirm the device with --confirm {be.name} "
                f"(you passed {args.confirm!r})")
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
        n_shots = sum(shots[n] for j in jobs for n in j)
        print(f"REAL submission to {stamp['name']} ({stamp['num_qubits']}q): {len(jobs)} jobs, "
              f"{n_shots} shots")
    elif T.is_real_backend(be):
        # SamplerV2(mode=<IBMBackend>) submits to hardware whatever we print
        raise SystemExit(
            f"--target {args.target} resolves to the LIVE device {be.name}; submitting without --real "
            f"would still run on hardware and spend the allocation. Use --real --confirm {be.name} to "
            f"submit deliberately, or --target fake:nighthawk to rehearse.")
    else:
        print(f"local testing mode on {T.backend_label(be)}: {len(jobs)} jobs")
    est_s = sum(shots[n] for j in jobs for n in j) * _rep
    try:
        recs = CP.submit(mode, pubs, info, shots, jobs, lat, emb, args.basis, args.out, service,
                         args.guard, tag=args.tag, log=log, est_seconds=est_s,
                         strict_guard=not args.no_strict_guard, batch=not args.no_batch,
                         estimate_wait=args.estimate_wait, job_indices=args.only_jobs,
                         twirl_gates=_twirl_gates(args), pre_twirl=args.pre_twirl,
                         twirl_per_job=getattr(args, "twirl_per_job", 1))
    except CP.BudgetError as e:
        raise SystemExit(f"budget guard: {e}")
    per_job = getattr(args, "twirl_per_job", 1)
    jobs_per_group = (args.pre_twirl + per_job - 1) // per_job if args.pre_twirl > 1 else 1
    expected_jobs = len(jobs) * jobs_per_group
    if len(recs) < expected_jobs:
        raise SystemExit(
            f"submission stopped early: {len(recs)} of {expected_jobs} job(s) kept; "
            f"inspect the job records in {args.out} before retrying")
    if not args.real and args.fetch:
        CP.fetch_all([(r["job"], r["meta"]) for r in recs], args.out, log=log)


def cmd_gauss_check(args):
    """Gauss-law check of the layout from the t = 0 reference pub (layout_check)."""
    import numpy as np
    from . import layout_check as LC
    lat = Lattice(args.ns)
    try:
        lo, hi = (int(x) for x in args.sites.split("-"))
    except ValueError:
        raise SystemExit(f"--sites takes LO-HI, e.g. 20-28, got {args.sites!r}")
    layout = None
    if args.job:
        import json
        with open(args.job) as f:
            layout = json.load(f).get("initial_layout")
    z = np.load(args.bits, allow_pickle=True)
    try:
        name, arr = LC.find_reference(z, args.card)
    except ValueError as e:
        raise SystemExit(f"{args.bits}: {e}")
    g, err = LC.gauss_profile(arr, lat)
    center = args.center if args.center is not None else CENTER
    try:
        res = LC.check(g, err, range(lo, hi + 1), center=center, min_ratio=args.min_ratio)
    except ValueError as e:
        raise SystemExit(f"invalid Gauss-check configuration: {e}") from e
    print(LC.format_report(name, res, layout, lat))
    if args.record:
        LC.write_record(args.record, {"kind": "gauss-check", "bits": args.bits, "pub": name, "ns": args.ns,
                                      "sites": [lo, hi], "layout": layout, "shots": int(len(arr)),
                                      "G": [float(v) for v in g], "err": [float(v) for v in err], **res})
        print(f"record: {args.record}")
    if res["status"] != "PASS":
        raise SystemExit(1)


def cmd_fetch(args):
    from . import campaign as CP
    items = []
    for path in args.meta:
        with open(path) as f:
            meta = json.load(f)
        items.append((meta["job_id"], meta))
    # a twirl group's other instance records live next to the ones given
    CP.fetch_all(items, args.out, log=log, meta_dir=os.path.dirname(os.path.abspath(args.meta[0])))


def cmd_qpdf(args):
    """The width scan's reduction: bilinears -> h(m) -> q(x) -> <x>, per card."""
    import numpy as np
    from . import analyze as A
    by_card = A.qpdf_bits_by_card(args.bits)
    if not by_card:
        raise SystemExit(f"no qpdf pubs in {list(args.bits)}; the qpdf-scan preset produces them")
    ref = None
    if args.refs and pathlib.Path(args.refs).exists():
        ref = np.load(args.refs, allow_pickle=True)
    lat = Lattice(args.ns)
    rows = []
    for card in sorted(by_card):
        if A.qpdf_vacuum_card(card, by_card) is None and "_vac" in card:
            continue                                  # the vacuum is the subtrahend, not a row
        vac = A.qpdf_vacuum_card(card, by_card)
        if vac is None and not args.no_vacuum:
            log(f"{card}: no matching vacuum card in these bits; run with --no-vacuum to reduce "
                f"the disconnected bilinears anyway")
            continue
        cd = C.load_card(card)
        center = _center_for(cd, args.ns)
        k0 = args.k0 if args.k0 else cd.get("block", {}).get("k0")
        if not k0:
            log(f"{card}: no k0 on the card; pass --k0")
            continue
        r = A.qpdf_reduce(by_card[card], lat, center, k0, ms=tuple(args.ms),
                          vac_bits_by_setting=by_card.get(vac) if vac else None, seed=args.seed)
        r["card"], r["vacuum_card"] = card, vac or ""
        path = args.out.format(card=card)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, **r)
        key = _qpdf_ref_key(card)
        dev = ""
        if ref is not None and f"{key}_x" in ref.files:
            xr = float(ref[f"{key}_x"])
            dev = f"  ideal {xr:.4f}  ({(r['x'] - xr) / max(r['x_err'], 1e-12):+.1f} sigma)"
        rows.append(f"{card:24} <x> = {r['x']:.4f} +- {r['x_err']:.4f}  "
                    f"norm {r['norm']:.4f}  h(0) {r['h'][len(args.ms)].real:+.4f}"
                    + ("" if r["h0_measured"] else " (NOT measured: no qZ pub)") + dev + f"  -> {path}")
    print("\n".join(rows) if rows else "nothing reduced")


def _qpdf_ref_key(card: str) -> str:
    """'relA_k1.26_s0.75_ns50' -> 'relA_s0.75', the key in qpdf_card_refs.npz."""
    tag = "relA" if card.startswith("relA") else "prod"
    for part in card.split("_"):
        if part.startswith("s") and part[1:].replace(".", "").isdigit():
            return f"{tag}_s{float(part[1:]):.2f}"
    return f"{tag}_vac"


def cmd_analyze(args):
    from . import analyze as A
    from . import campaign as CP
    from scripts.run_outputs import analysis_directory
    if args.list_prefixes:
        print("prefixes present:", A.available_prefixes(args.bits) or "(none: unprefixed pubs only)")
        return
    if args.run_dir:
        directory = analysis_directory(args.run_dir)
        args.out = str(directory / ("qpdf_{card}.npz" if args.qpdf else "slice_{comp}_t{t:.1f}.npz"))
        print(f"analysis: {directory}")
    elif not args.out:
        raise SystemExit("analyze requires --run-dir or --out")
    # Explicit templates must not replace earlier reductions either.
    import glob
    import re
    pattern = re.sub(r"\{[^}]+\}", "*", args.out)
    if glob.glob(pattern):
        raise FileExistsError(f"Output already exists for {args.out}; choose a new output")
    if args.qpdf:
        return cmd_qpdf(args)
    card = C.load_card(args.card)
    center = _center_for(card, args.ns)
    prefix = args.prefix
    if prefix is None and args.preset:
        prefix = CP.name_prefix(args.preset, args.card)
    A.analyze(args.bits, _ideal_template(args), args.out, args.ns, center, args.times, args.components,
              card["couplings"]["eta"], args.backend, log=log, prefix=prefix, card=args.card,
              select_by_card=args.by_card, wing_surrogate=args.wing_surrogate,
              im=args.im, postselect=args.postselect, rounds=args.postselect_rounds)


def cmd_acceptance(args):
    from . import acceptance as AC
    from . import record as R
    from datetime import datetime, timezone
    from pathlib import Path
    import re

    record_path = args.record
    if record_path is None:
        now = datetime.now(timezone.utc)
        backend = re.sub(r"[^A-Za-z0-9_.-]+", "-", args.target)
        backend = backend.removeprefix("ibm_").strip(".-") or "hardware"
        record_path = (Path("data/hw/runs") / backend / now.strftime("%Y-%m-%d")
                       / f"acceptance_{now.strftime('%H-%M-%S_%fZ')}.json")
    rec = AC.run(args.target, args.preset or ["relA-core", "prod-bridge", "vac-w00", "qpdf-scan"],
                 ns=args.ns, basis=args.basis, level=args.level, mode=args.mode,
                 require_real=args.require_real, cache_dir=args.cache, threads=args.threads,
                 budget=args.budget, rep_time=args.rep_time, tol=args.tol, times=args.times,
                 wing_surrogate=args.wing_surrogate, rehearse_shots=args.accept_shots,
                 qpdf_shots=args.qpdf_shots, vac_shot_factor=args.vac_shot_factor,
                 kappa_tol=args.kappa_tol, refs=args.refs,
                 keep_rehearsal=args.keep_rehearsal, log=log,
                 exclude_qubits=_excluded_qubits(args), exclude_edges=_excluded_edges(args),
                 mirror_eps=args.mirror_eps, twirl_gates=_twirl_gates(args), pre_twirl=args.pre_twirl,
                 min_core_t2_us=_core_t2(args), packet=_packet(args), **_error_cuts(args))
    path = R.write_record(record_path, "acceptance", rec, rec["status"])
    print()
    print(R.summarize({"kind": "acceptance", **rec, "env": R.env_stamp(), "git": R.git_stamp()}))
    print(f"\nrecord: {path}")
    if rec["status"] == R.FAIL:
        raise SystemExit(1)


def _require_acceptance(args, root):
    """A bundle is a claim that this exact tree was validated.  Refuse to make
    the claim without a record, on a record that failed, or on a record whose
    files no longer hash to what is about to be shipped."""
    from . import record as R
    path = pathlib.Path(args.acceptance)
    hint = (f"  PYTHONPATH=. python -m htq_hw --ns {args.ns} acceptance --level full "
            f"--target <device> --record {path}")
    if not path.exists():
        raise SystemExit(f"no acceptance record at {path}; run\n{hint}")
    rec = R.load_record(path)
    if rec.get("kind") != "acceptance":
        raise SystemExit(f"{path} is a {rec.get('kind')!r} record, not an acceptance record")
    if rec.get("status") == R.FAIL:
        raise SystemExit("the acceptance record FAILED:\n  "
                         + "\n  ".join(rec.get("failures", [])) + f"\nfix, then re-run\n{hint}")
    if rec.get("level") != "full" and not args.allow_fast:
        raise SystemExit(f"{path} is level={rec.get('level')!r}: a bundle needs the full level "
                         f"(check + rehearse), or --allow-fast to ship an unrehearsed package")
    now = R.file_hashes(root)
    was = rec.get("files", {})
    changed = sorted(f for f, h in was.items() if now.get(f) != h)
    added = sorted(f for f in now if f not in was)
    if changed or added:
        raise SystemExit(
            f"the package changed since {path} was written: {len(changed)} modified"
            + (f" ({changed[:4]})" if changed else "") + f", {len(added)} new"
            + (f" ({added[:4]})" if added else "") + f"\nre-run acceptance on this tree\n{hint}")
    if rec.get("warnings") and not args.accept_warnings:
        raise SystemExit("the acceptance record passed with warnings:\n  "
                         + "\n  ".join(rec["warnings"])
                         + "\nship anyway with --accept-warnings, which records them in the bundle")
    return rec, now


def cmd_bundle(args):
    import io
    import zipfile
    from contextlib import redirect_stdout
    from . import record as R
    root = pathlib.Path(__file__).parent
    out = pathlib.Path(args.out or f"htq_hw_{__version__}.zip")
    rec, hashes = _require_acceptance(args, root)
    buf = io.StringIO()
    with redirect_stdout(buf):
        cmd_audit(args)
    files = [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and p.suffix in (".py", ".json", ".txt", ".md", ".npz")]
    manifest = "".join(f"{h}  htq_hw/{f}\n" for f, h in sorted(hashes.items()))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"htq_hw/{p.relative_to(root)}")
        z.writestr("htq_hw/run_audit.txt", buf.getvalue())
        z.writestr("htq_hw/ACCEPTANCE.json", json.dumps(rec, indent=1, default=str))
        z.writestr("htq_hw/ACCEPTANCE.txt", R.summarize(rec))
        z.writestr("htq_hw/MANIFEST.sha256", manifest)
        if args.report_json and pathlib.Path(args.report_json).exists():
            rows = json.load(open(args.report_json))
            z.writestr("htq_hw/report_table.txt", T.format_table(rows))
        z.writestr("htq_hw/BUNDLE.txt", f"htq_hw {__version__} bundled {time.strftime('%Y-%m-%d %H:%M')}\n"
                   f"{len(files)} package files; run: pip install -r htq_hw/requirements.txt; "
                   f"python -m htq_hw report --targets fake:boston fake:nighthawk\n"
                   f"acceptance {rec['status']} (level {rec.get('level')}) on "
                   f"{rec.get('target', {}).get('label')} written {rec.get('written')}; "
                   f"verify with: sha256sum -c htq_hw/MANIFEST.sha256\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(files)} files); "
          f"acceptance {rec['status']}, level {rec.get('level')}, "
          f"{len(hashes)} files hashed in MANIFEST.sha256")


def _add_campaign_args(p):
    p.add_argument("--target", default="fake:boston")
    p.add_argument("--basis", default="cz", choices=["cz", "rzz"])
    p.add_argument("--mode", default="auto", choices=["auto", "ring", "ladder", "grid", "transpiler"])
    p.add_argument("--times", type=float, nargs="+", default=None)
    p.add_argument("--j1-mirrors", action="store_true")
    p.add_argument("--dither", action="store_true")
    p.add_argument("--im", action="store_true")
    p.add_argument("--dt-half", action="store_true",
                   help="Trotter-systematic control: repeat --dt-half-times with dt = 0.25 (mirrors included)")
    p.add_argument("--dt-half-times", type=float, nargs="+", default=list(CP_DT_HALF_TIMES))
    p.add_argument("--preset", nargs="+", default=None, choices=list(__import__("htq_hw.campaign", fromlist=["x"]).PRESET_NAMES),
                   help="compose campaign presets (each card's pubs carry a 'preset.card:' prefix)")
    p.add_argument("--budget", type=float, default=None, help="minutes at --rep-time (default 36, 180 with presets)")
    p.add_argument("--weighting", default=None, choices=["equal", "kappa"],
                   help="shots per pub: equal (default with presets) or kappa-weighted (default otherwise)")
    p.add_argument("--shots-per-pub", type=int, default=60000)
    p.add_argument("--rep-time", type=_positive_seconds, default=None, metavar="SECONDS",
                   help="seconds per shot; overrides the backend estimate (default: estimate on "
                        "real backends, 250 us otherwise)")
    p.add_argument("--mirror-floor", type=int, default=30000)
    p.add_argument("--max-pubs", type=int, default=8)
    p.add_argument("--ideal", default=None, help="ideal grid template with {family}")
    p.add_argument("--cache", default=str(pathlib.Path.home() / ".cache" / "htq_hw"))


def _nonnegative_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a finite, non-negative number of seconds")
    return seconds


def _positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a finite, positive number of seconds")
    return seconds


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m htq_hw", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", default=DEFAULT_CARD)
    ap.add_argument("--ns", type=int, default=NS)
    ap.add_argument("--exclude-qubits", default="", metavar="Q,Q,...",
                    help="physical qubits the embedding must not use (on top of what the backend marks "
                         "non-operational), comma-separated, e.g. 17,62,77: the dead matter qubits and "
                         "the bad link qubit of the 2026-10-06 phoenix ladder")
    ap.add_argument("--exclude-edges", default="", metavar="U-V,U-V,...",
                    help="physical couplers the embedding must not use, comma-separated U-V pairs")
    ap.add_argument("--max-readout-error", type=float, default=None, metavar="P",
                    help="drop qubits whose calibrated readout error exceeds P (and qubits with no "
                         "readout calibration), e.g. 0.03")
    ap.add_argument("--max-2q-error", type=float, default=None, metavar="P",
                    help="drop couplers where a two-qubit gate of the run's basis (rzz and CZ for "
                         "--basis rzz) exceeds P or has no calibration, e.g. 0.01")
    ap.add_argument("--min-t2", type=float, default=None, metavar="US",
                    help="reject candidate layouts whose Hadamard-test core (the insertion site, its two "
                         "neighbours, their links and the ancilla) has a qubit with calibrated T2 below "
                         "US microseconds or none, e.g. 100: the 2026-11-08 chicago layout put the "
                         "insertion site on a 70 us qubit and its mirror collapsed")
    ap.add_argument("--packet", default=None, metavar="LO-HI",
                    help="protect the packet region, matter sites LO..HI with their links and the "
                         "ancilla, e.g. 20-28: try every placement of the insertion site on the "
                         "cycle (both directions), match link and ancilla qubits by calibration, "
                         "and rank layouts by the region's readout, T2 and coupler errors. The "
                         "2026-11-10/11 chicago layout passed every cut with a 23 us link qubit and "
                         "1.4-4.5%% couplers at sites 26-28")
    ap.add_argument("--packet-min-t2", type=float, default=None, metavar="US",
                    help="with --packet: reject layouts with a packet-region qubit below US us T2")
    ap.add_argument("--packet-max-2q-error", type=float, default=None, metavar="P",
                    help="with --packet: reject layouts with a packet-region coupler above P")
    ap.add_argument("--packet-max-readout-error", type=float, default=None, metavar="P",
                    help="with --packet: reject layouts with a packet-region qubit reading out worse than P")
    ap.add_argument("--allow-transpiler", action="store_true",
                    help="permit a transpiler-chosen layout when no ladder/ring fits. Off by default: "
                         "it roughly doubles the two-qubit count and skips the layout-preservation "
                         "assertion the mirror mitigation depends on")
    ap.add_argument("--mirror-eps", type=float, default=None, metavar="ANGLE",
                    help=f"total angle of the mirror block (default {MIRROR_EPS:g}); a diagnostic "
                         "raises it to e.g. 0.05 when the near-zero mirror misbehaves. Recorded in "
                         "the acceptance record and every job's options")
    ap.add_argument("--twirl-gates", choices=["auto", "on", "off"], default="auto",
                    help="Sampler two-qubit gate twirling: auto = on for CZ, off for rzz (the "
                         "Runtime refuses it for fractional gates, error 1519); off overrides "
                         "for CZ. Recorded with the jobs. To twirl rzz circuits use --pre-twirl")
    ap.add_argument("--pre-twirl", type=int, default=0, metavar="K",
                    help="transpile-time Pauli twirling: every pub becomes K twirled instances of "
                         "its ISA circuit (cz: 16-pair Clifford twirl, rzz: 8-pair commutant twirl; "
                         "two-qubit skeleton unchanged), submitted as K pubs of shots/K in K "
                         "instance jobs and merged back by fetch under the pub's own name. The "
                         "Sampler's gate twirling is off. Recorded with the jobs (options.pre_twirl, twirl)")
    ap.add_argument("--twirl-per-job", type=int, default=1, metavar="P",
                    help="with --pre-twirl K: pack P consecutive instances into each job, so a job "
                         "of n pubs is sent as ceil(K/P) jobs of up to nP pubs instead of K jobs of n. "
                         "The Runtime charges ~3.4 s per job and ~0.1 s per pub (chicago, 2026-11-11), "
                         "so K = 16 or 32 needs P > 1. Default 1 (one instance per job)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit").set_defaults(fn=cmd_audit)
    e = sub.add_parser("embed")
    e.add_argument("--targets", nargs="+", default=["fake:boston", "fake:nighthawk"])
    e.add_argument("--basis", default="cz", choices=["cz", "rzz"])
    e.add_argument("--mode", default="auto", choices=["auto", "ring", "ladder", "grid", "transpiler"])
    e.set_defaults(fn=cmd_embed)
    r = sub.add_parser("report")
    r.add_argument("--targets", nargs="+", default=["fake:boston", "fake:nighthawk"])
    r.add_argument("--steps", nargs="+", type=int, default=[1, 12])
    r.add_argument("--basis", nargs="+", default=["cz", "rzz"], choices=["cz", "rzz"])
    r.add_argument("--gadget", nargs="+", default=["J0", "J1a"], choices=["J0", "J1a", "J1b"])
    r.add_argument("--mode", default="auto", choices=["auto", "ring", "ladder", "grid", "transpiler"])
    r.add_argument("--cache", default=str(pathlib.Path.home() / ".cache" / "htq_hw"),
                   help="qpy cache directory ('' disables)")
    r.add_argument("--seed", type=int, default=T.SEED)
    r.add_argument("--json", default=None, help="write the rows as JSON")
    r.set_defaults(fn=cmd_report)
    pl = sub.add_parser("plan")
    _add_campaign_args(pl)
    pl.add_argument("--json", default=None)
    pl.set_defaults(fn=cmd_plan)
    idl = sub.add_parser("ideal")
    idl.add_argument("--times", type=float, nargs="+", default=None)
    idl.add_argument("--families", nargs="+", default=["j0", "j1p1", "j1p2"])
    idl.add_argument("--ideal", default=None)
    idl.add_argument("--mirror", action="store_true")
    idl.add_argument("--cap", type=int, default=512)
    idl.add_argument("--trunc", type=float, default=1e-10)
    idl.add_argument("--threads", type=int, default=2)
    idl.add_argument("--cache", default=str(pathlib.Path.home() / ".cache" / "htq_hw"))
    idl.add_argument("--append-to", default=None, metavar="TEMPLATE",
                     help="existing grid template with {family} (e.g. a card's ideal_{family}.npz) to add "
                          "the new time rows to, keeping its own rows (sim.append_ideal_rows)")
    idl.set_defaults(fn=cmd_ideal)
    ck = sub.add_parser("check")
    _add_campaign_args(ck)
    ck.add_argument("--families", nargs="+", default=["j0", "j1p1", "j1p2"])
    ck.add_argument("--tol", type=float, default=5e-3)
    ck.add_argument("--cap", type=int, default=512)
    ck.add_argument("--threads", type=int, default=2)
    ck.add_argument("--record", default=None, help="write a machine-readable check record here")
    ck.set_defaults(fn=cmd_check)
    rh = sub.add_parser("rehearse")
    _add_campaign_args(rh)
    rh.add_argument("--out", default="data/hw/rehearsal")
    rh.add_argument("--shots-scale", type=float, default=0.01)
    rh.add_argument("--shots", type=int, default=None, help="fixed shots per pub (overrides the plan)")
    rh.add_argument("--noise", type=float, nargs=2, metavar=("P2", "P1"), default=None)
    rh.add_argument("--record", default=None, help="write a machine-readable rehearsal record here")
    rh.add_argument("--wing-surrogate", default=C.ref_path("wing_surrogate_{tag}.npz"), metavar="NPZ",
                    help="wing-anchor target for slices whose ideal grid stops short")
    rh.add_argument("--seed", type=int, default=0)
    rh.add_argument("--n-traj", type=int, default=8, help="noise trajectories (batches) per pub")
    rh.add_argument("--cap", type=int, default=512)
    rh.add_argument("--threads", type=int, default=2)
    rh.set_defaults(fn=cmd_rehearse)
    sb = sub.add_parser("submit")
    _add_campaign_args(sb)
    sb.add_argument("--real", action="store_true", help="submit to the real backend named by --target")
    sb.add_argument("--confirm", default=None, metavar="BACKEND",
                    help="required with --real: the resolved backend name, typed out, so a real "
                         "submission cannot happen by accident")
    sb.add_argument("--require-layout", default=None, metavar="RECORD",
                    help="before building or submitting, require the selected embedding to match a "
                         "successful full live acceptance record (same backend, Ns and basis); "
                         "checks layout only, not the other run options")
    sb.add_argument("--fetch", action="store_true", help="local mode: fetch bits immediately")
    sb.add_argument("--shots-scale", type=float, default=1.0)
    sb.add_argument("--only-jobs", type=int, nargs="+", default=None)
    sb.add_argument("--guard", type=float, default=0.85,
                    help="fraction of the remaining allocation a submission may claim")
    sb.add_argument("--estimate-wait", type=_nonnegative_seconds, default=ESTIMATE_WAIT_SECONDS,
                    metavar="SECONDS", help="wait for a missing job estimate, refreshing every 5 s "
                    "(default 60; 0 checks once; API request time may extend the wait)")
    sb.add_argument("--no-strict-guard", action="store_true",
                    help="proceed without waiting if a job estimate or remaining allocation "
                    "cannot be read; explicit over-budget checks still apply")
    sb.add_argument("--no-batch", action="store_true",
                    help="submit job by job instead of inside one Batch")
    sb.add_argument("--tag", default="")
    sb.add_argument("--out", default="data/hw")
    sb.set_defaults(fn=cmd_submit)
    ft = sub.add_parser("fetch")
    ft.add_argument("meta", nargs="+", help="data/hw/htq_job_<id>.json files")
    ft.add_argument("--out", default="data/hw")
    ft.set_defaults(fn=cmd_fetch)
    gc = sub.add_parser("gauss-check", help="Gauss-law check of a layout from its t = 0 reference pub: "
                        "run on the fetched first job before submitting the rest")
    gc.add_argument("bits", help="htq_bits_<id>.npz holding the j0 t=0 Z-readout pub")
    gc.add_argument("--card", default=None, help="card of the reference pub when several are present")
    gc.add_argument("--sites", default="20-28", metavar="LO-HI", help="packet sites to check (default 20-28)")
    gc.add_argument("--center", type=int, default=None, help=f"insertion site (default {CENTER})")
    gc.add_argument("--min-ratio", type=float, default=0.5,
                    help="every packet site's syndrome must be >= this fraction of the far-site median "
                         "(default 0.5: ibm_phoenix 2026-10-06 passes at 0.62, ibm_chicago 2026-11-11 "
                         "fails at 0.17)")
    gc.add_argument("--job", default=None, help="the job record, to print the qubits of each site")
    gc.add_argument("--record", default=None, help="write the result as JSON here")
    gc.set_defaults(fn=cmd_gauss_check)
    an = sub.add_parser("analyze")
    an.add_argument("bits", nargs="+", help="data/hw/htq_bits_<id>.npz files (one per job)")
    an.add_argument("--ideal", default=None)
    from scripts.run_outputs import add_analysis_arguments
    add_analysis_arguments(an, required=False,
                           output_help="explicit output template: {comp}/{t} for tensors, {card} for qPDF")
    an.add_argument("--times", type=float, nargs="+", default=None)
    an.add_argument("--components", nargs="+", default=["00", "10", "01", "11"])
    an.add_argument("--backend", default="")
    an.add_argument("--prefix", default=None,
                    help="'preset.card:' pub-name prefix selecting one card of a composed campaign")
    an.add_argument("--preset", default=None, help="with --card, derives --prefix")
    an.add_argument("--by-card", action="store_true",
                    help="select every pub of --card whatever preset it came from "
                         "(a card can be in several presets)")
    an.add_argument("--list-prefixes", action="store_true",
                    help="list the prefixes present in the bits files and exit")
    an.add_argument("--im", default=None, action=argparse.BooleanOptionalAction,
                    help="reduce the Y-ancilla pubs into Im C_cal (default: on when "
                         "any Y pub is present).  --no-im forces the real part only")
    an.add_argument("--wing-surrogate", default=C.ref_path("wing_surrogate_{tag}.npz"), metavar="NPZ",
                    help="wing-anchor target for slices whose ideal grid stops short "
                         "(scripts/wing_surrogate.py build)")
    an.add_argument("--postselect", type=int, default=0, metavar="W",
                    help="Gauss-law post-selection: keep only the shots on which the 2W+1 checks "
                         "around the insertion all pass, in every Z-setting pub (physics, mirror, "
                         "plain, reference) before the estimators; 0 = off.  XY pubs are unfiltered")
    an.add_argument("--postselect-rounds", action="store_true",
                    help="gauss-midcircuit pubs: also drop the shots with a non-trivial syndrome in "
                         "any mid-circuit extraction round; the slice keeps the acceptance per round")
    an.add_argument("--qpdf", action="store_true",
                    help="reduce the qpdf-scan bilinears instead of the W slices: "
                         "connected h(m) -> q(x) -> <x> per card")
    an.add_argument("--ms", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="--qpdf separations")
    an.add_argument("--k0", type=float, default=None, help="--qpdf boost (default: from the card)")
    an.add_argument("--refs", default=C.ref_path("qpdf_card_refs.npz"),
                    help="--qpdf ideal references to compare against ('' to skip)")
    an.add_argument("--no-vacuum", action="store_true",
                    help="--qpdf: reduce without the vacuum subtraction (disconnected)")
    an.add_argument("--seed", type=int, default=0)
    an.set_defaults(fn=cmd_analyze)
    ac = sub.add_parser("acceptance", help="validate everything and write a record; bundle requires it")
    ac.add_argument("--target", default="fake:nighthawk")
    ac.add_argument("--basis", choices=["cz", "rzz"], default="cz")
    ac.add_argument("--mode", choices=["auto", "ring", "ladder", "grid", "transpiler"], default="auto")
    ac.add_argument("--preset", nargs="+", default=None)
    ac.add_argument("--level", choices=["fast", "full"], default="fast")
    ac.add_argument("--require-real", action="store_true",
                    help="fail unless the target is the live device (use before a real run)")
    ac.add_argument("--record", default=None,
                    help="report path (default: data/hw/runs/<backend>/<UTC-date>/acceptance_<UTC-time>.json)")
    ac.add_argument("--times", type=float, nargs="+", default=None)
    ac.add_argument("--tol", type=float, default=5e-3)
    ac.add_argument("--budget", type=float, default=180.0)
    ac.add_argument("--rep-time", type=_positive_seconds, default=250e-6, metavar="SECONDS",
                    help="seconds per shot used for the budget estimate (default: 250 us)")
    ac.add_argument("--cache", default=str(pathlib.Path.home() / ".cache" / "htq_hw"),
                    help="qpy / prep-MPS cache ('' disables); the full level needs it")
    ac.add_argument("--threads", type=int, default=2)
    ac.add_argument("--qpdf-shots", type=int, default=4000,
                    help="rehearsal shots for quasi-PDF pubs, 68%% of the pub count and unrelated "
                         "to the tightest check; raising them makes a known systematic's pull grow "
                         "as sqrt(N) and eventually trip the gate")
    ac.add_argument("--vac-shot-factor", type=int, default=2,
                    help="multiplier on --qpdf-shots for vacuum cards: one vacuum sample is "
                         "subtracted from all three width cards of its coupling, so its fluctuation "
                         "lands in all three pulls identically")
    ac.add_argument("--accept-shots", type=int, default=8000,
                    help="shots per pub in the level=full rehearsal (statistics, not physics). "
                         "Costs no QPU: this is the local Aer rehearsal, not the device plan. "
                         "4000 leaves the J1 kappa estimator shot-limited at |kappa-1| ~ 0.19 "
                         "against a 0.25 tolerance; 16000 halves that for ~4 s per pub.")
    ac.add_argument("--keep-rehearsal", default=None, metavar="DIR",
                    help="keep the sampled bits here instead of a temp dir, so a failing "
                         "analysis can be re-run without resampling (over an hour at Ns=50)")
    ac.add_argument("--refs", default=C.ref_path("qpdf_card_refs.npz"),
                    help="ideal <x> references the rehearsed qpdf cards are checked against")
    ac.add_argument("--kappa-tol", type=float, default=0.25,
                    help="allowed |kappa(center) - 1| in the noiseless rehearsal")
    ac.add_argument("--wing-surrogate", default=C.ref_path("wing_surrogate_{tag}.npz"),
                    help="wing-anchor target for cards whose grids stop short ({tag} -> prod/relA)")
    ac.set_defaults(fn=cmd_acceptance)

    bd = sub.add_parser("bundle")
    bd.add_argument("--out", default=None)
    bd.add_argument("--report-json", default=None)
    bd.add_argument("--acceptance", default="data/hw/acceptance.json",
                    help="acceptance record this bundle claims to satisfy")
    bd.add_argument("--accept-warnings", action="store_true",
                    help="ship despite recorded warnings (they travel in ACCEPTANCE.txt)")
    bd.add_argument("--allow-fast", action="store_true",
                    help="ship on a level=fast record: no check, no rehearsal")
    bd.set_defaults(fn=cmd_bundle)
    args = ap.parse_args(argv)
    bad = check_versions()
    if bad:
        log("WARNING: this environment does not match htq_hw/requirements.txt: " + "; ".join(bad)
            + " -- the mirror-skeleton invariant is version sensitive; "
              "pip install -r htq_hw/requirements.txt")
    if getattr(args, "cache", None) == "":
        args.cache = None
    if getattr(args, "mirror_eps", None) is not None:
        import htq_hw
        htq_hw.set_mirror_eps(args.mirror_eps)
        log(f"mirror block total angle set to {args.mirror_eps:g} (default {MIRROR_EPS:g})")
    if getattr(args, "pre_twirl", 0) == 1 or getattr(args, "pre_twirl", 0) < 0:
        raise SystemExit("--pre-twirl needs K >= 2 instances (0 disables it)")
    tpj = getattr(args, "twirl_per_job", 1)
    if tpj < 1 or (tpj > 1 and not (getattr(args, "pre_twirl", 0) >= tpj)):
        raise SystemExit("--twirl-per-job P needs 1 <= P <= K with --pre-twirl K")
    if hasattr(args, "basis"):
        # refuse the Runtime-rejected combination here, not after the acceptance has passed
        from . import campaign as CP
        try:
            CP.gate_twirling(args.basis == "rzz", _twirl_gates(args), getattr(args, "pre_twirl", 0))
        except ValueError as e:
            raise SystemExit(str(e))
    if getattr(args, "weighting", None) is None and hasattr(args, "preset"):
        args.weighting = "equal" if args.preset else "kappa"
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
