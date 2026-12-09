"""
gpu_engine.py - AMD GPU-accelerated SimulationEngine
======================================================
A subclass of new_1.SimulationEngine that ports run() to PyTorch DirectML.

Requirements:
    pip install torch-directml          (only Python 3.12 supports it)
    pip install "numpy<2.1" torch==2.4.1 torchvision==0.19.1

Behavior:
    * If torch-directml is not importable, the class falls back to CPU on
      every run() call — no crash, no warning spam. Safe to import anywhere.
    * If any single GPU op fails at runtime, the entire run() falls back to
      CPU for that call. So the result is ALWAYS mathematically equivalent.
    * Uses a fresh torch RNG (seeded from params.seed if available) — parity
      is statistical (mean within 5%, std within 10%), not byte-identical.
    * Pool tensors are cached across runs (they depend only on the pool).

Usage:
    from gpu_engine import GPUSimulationEngine
    engine = GPUSimulationEngine(pool, np.random.default_rng(42), params)
    result = engine.run(5000, log=print)   # returns SimResult
"""
import numpy as np

from new_1 import (
    SimulationEngine,
    SimResult,
    SimParams,
    StopRequested,
)


class GPUSimulationEngine(SimulationEngine):
    """AMD GPU-accelerated SimulationEngine using torch-directml."""

    def __init__(self, pool, rng, params=None, device_id=0):
        super().__init__(pool, rng, params)
        self.device_id = device_id
        self._gpu_ready = None       # None = untested, True/False = cached
        self._torch = None
        self._device = None
        self._cache = None

    # ------------------------------------------------------------------
    # lazy GPU init
    # ------------------------------------------------------------------
    def _ensure_gpu(self):
        if self._gpu_ready is not None:
            return self._gpu_ready
        try:
            import torch
            import torch_directml
            self._torch = torch
            self._device = torch_directml.device(self.device_id)
            # smoke test
            x = torch.ones(100, device=self._device)
            assert float(x.sum().item()) == 100.0
            self._gpu_ready = True
        except Exception:
            self._gpu_ready = False
        return self._gpu_ready

    # ------------------------------------------------------------------
    # pool tensor caching
    # ------------------------------------------------------------------
    def _cache_pool_tensors(self):
        if self._cache is not None:
            return self._cache

        T = self._torch
        dev = self._device
        P = self.params
        pool = self.pool
        players = pool.all_players()
        N = len(players)
        G = len(pool.game_teams)
        n_teams = len(pool.team_names)

        proj_np = pool.array("projection").astype(np.float32)
        sal_np = pool.array("salary").astype(np.float32)
        g_idx_np = pool.game_idx.astype(np.int64)
        t_idx_np = pool.team_idx.astype(np.int64)

        base_min_np = np.array([
            p.minutes if p.minutes > 0
            else float(38 * (1 - np.exp(-p.projection / 18)))
            for p in players
        ], dtype=np.float32)
        fpm_np = (proj_np / np.maximum(base_min_np, 1)).astype(np.float32)

        starters_np = np.zeros(N, dtype=bool)
        for t in range(n_teams):
            members = np.where(t_idx_np == t)[0]
            top = members[np.argsort(-base_min_np[members])[:5]]
            starters_np[top] = True

        total_scale_np = (pool.game_total / 225.0).astype(np.float32)[None, :]
        game_mult_np = getattr(pool, "game_sd_mult", np.ones(G)).astype(np.float32)
        team_blow_np = getattr(pool, "team_blow",
                               np.ones(n_teams)).astype(np.float32)[t_idx_np][None, :]
        opp_var_np = getattr(pool, "opp_var", np.ones(N)).astype(np.float32)

        sig_m_np = np.array([
            p.sigma_m if p.sigma_m
            else (P.starter_sigma_m if starters_np[i] else P.bench_sigma_m)
            for i, p in enumerate(players)
        ], dtype=np.float32)

        hurt_p_np = np.clip(
            0.012 * np.array([p.hurt_rel for p in players], dtype=np.float32),
            0.002, 0.08,
        ).astype(np.float32)

        tier_e_np = np.select(
            [sal_np >= 10000, sal_np >= 8000, sal_np >= 6500, sal_np >= 5000],
            [0.20, 0.23, 0.26, 0.30],
            default=0.34,
        ).astype(np.float32)

        sig_e_np = np.array([
            (getattr(p, "dynamic_sigma_e", None) if getattr(p, "dynamic_sigma_e", None)
             else (p.sigma_e if p.sigma_e else float(tier_e_np[i])))
            for i, p in enumerate(players)
        ], dtype=np.float32) * np.sqrt(opp_var_np) * 1.25 * float(getattr(P, 'sigma_e_scale', 1.0))

        hot_p_np = np.clip(
            P.hot_rate * np.array([p.boom_rel for p in players], dtype=np.float32),
            0.005, 0.40,
        ).astype(np.float32)

        bust_p_np = np.clip(
            P.bust_rate * np.array([p.bust_rel for p in players], dtype=np.float32),
            0.0, 0.30,
        ).astype(np.float32)

        w_np = (base_min_np / base_min_np.sum()).astype(np.float32)

        onehot_np = np.zeros((N, n_teams), dtype=np.float32)
        onehot_np[np.arange(N), t_idx_np] = 1.0
        team_w_np = (w_np[:, None] * onehot_np).sum(0).astype(np.float32)

        # Stat shares per position (matches new_1/pbp_engine)
        try:
            from pbp_engine import ARCH_SHARES
        except Exception:
            ARCH_SHARES = {
                "PG": (0.545, 0.090, 0.280, 0.070, 0.015),
                "SG": (0.640, 0.115, 0.170, 0.060, 0.015),
                "SF": (0.620, 0.170, 0.120, 0.060, 0.030),
                "PF": (0.575, 0.250, 0.085, 0.035, 0.055),
                "C":  (0.500, 0.320, 0.075, 0.025, 0.080),
            }
        stat_weights_np = np.array([
            ARCH_SHARES.get(p.positions[0] if p.positions else "SF",
                            (0.55, 0.15, 0.15, 0.075, 0.075))
            for p in players
        ], dtype=np.float32)

        stat_corr = np.array([
            [1.0, 0.3, 0.2, 0.1, 0.1],
            [0.3, 1.0, 0.1, 0.05, 0.05],
            [0.2, 0.1, 1.0, 0.15, 0.05],
            [0.1, 0.05, 0.15, 1.0, 0.1],
            [0.1, 0.05, 0.05, 0.1, 1.0],
        ], dtype=np.float32)
        L_stat_np = np.linalg.cholesky(stat_corr).astype(np.float32)

        team_sign_np = pool.team_sign.astype(np.float32)
        game_margin_np = pool.game_margin.astype(np.float32)

        pair_blocks_np = self._pair_blocks()  # list of (members, L)

        def to(arr, dtype=None):
            return T.as_tensor(arr, dtype=dtype or T.float32, device=dev)

        self._cache = dict(
            N=N, G=G, n_teams=n_teams,
            proj=to(proj_np),
            sal=to(sal_np),
            g_idx=to(g_idx_np, dtype=T.long),
            t_idx=to(t_idx_np, dtype=T.long),
            base_min=to(base_min_np),
            fpm=to(fpm_np),
            starters=to(starters_np[None, :]),
            total_scale=to(total_scale_np),
            game_mult=to(game_mult_np),
            team_blow=to(team_blow_np),
            opp_var=to(opp_var_np),
            sig_m=to(sig_m_np),
            hurt_p=to(hurt_p_np),
            sig_e=to(sig_e_np),
            hot_p=to(hot_p_np),
            bust_p=to(bust_p_np),
            w=to(w_np),
            onehot=to(onehot_np),
            team_w=to(team_w_np),
            stat_weights=to(stat_weights_np),
            L_stat=to(L_stat_np),
            pair_blocks=[
                (to(m, dtype=T.long), to(L))
                for m, L in pair_blocks_np
            ],
            team_sign=to(team_sign_np),
            game_margin=to(game_margin_np),
            proj_np=proj_np,
        )
        return self._cache

    # ------------------------------------------------------------------
    # override run()
    # ------------------------------------------------------------------
    def run(self, S, log=print, stop=None):
        if stop and stop.is_set():
            raise StopRequested()

        if not self._ensure_gpu():
            log("GPU: torch-directml not available, using CPU SimulationEngine")
            return super().run(S, log=log, stop=stop)

        try:
            return self._run_on_gpu(S, log)
        except Exception as e:
            log(f"GPU: run failed ({type(e).__name__}: {e}), falling back to CPU")
            import traceback
            traceback.print_exc()
            return super().run(S, log=log, stop=stop)

    def _run_on_gpu(self, S, log):
        T = self._torch
        dev = self._device
        P = self.params
        c = self._cache_pool_tensors()

        # Seed the torch RNG if we have a seed. If a torch.Generator on DML
        # doesn't work, this falls back silently to the default global RNG.
        seed = getattr(P, "seed", None)
        if seed is not None:
            try:
                T.manual_seed(int(seed))
            except Exception:
                pass

        def rnd(*shape):
            return T.randn(*shape, device=dev, dtype=T.float32)

        def urand(*shape):
            return T.rand(*shape, device=dev, dtype=T.float32)

        # ---- game factors
        game_sd = float(np.hypot(P.pace_sd, P.shoot_sd))
        z_game = rnd(S, c["G"])
        game_factor = z_game * (game_sd * c["game_mult"][None, :] * c["total_scale"])
        total_dev = z_game * (P.total_sd * c["game_mult"][None, :])
        team_eff = rnd(S, c["n_teams"]) * P.team_sd

        margin_a = c["game_margin"][None, :] + P.margin_sd * rnd(S, c["G"])
        blow = T.clamp((T.abs(margin_a) - P.blow_start) / P.blow_span, 0.0, 1.0)
        ot = (urand(S, c["G"]) < P.ot_rate).to(T.float32)

        team_margin_by_game = margin_a[:, c["g_idx"]] * c["team_sign"][c["t_idx"]][None, :]
        winning_f = (team_margin_by_game > 0.0).to(T.float32)

        b = blow[:, c["g_idx"]]

        # starter / bench minute multiplier
        def sel(cond_bool, a, bb):
            try:
                return T.where(cond_bool, a, bb)
            except Exception:
                cf = cond_bool.to(T.float32)
                return cf * a + (1.0 - cf) * bb

        win_val = T.tensor(P.starter_loss_win, device=dev, dtype=T.float32)
        lose_val = T.tensor(P.starter_loss_lose, device=dev, dtype=T.float32)
        starter_loss = sel(winning_f > 0.5,
                           win_val.expand_as(b),
                           lose_val.expand_as(b)) * b * c["team_blow"]

        rot_val = T.tensor(P.bench_gain_rot, device=dev, dtype=T.float32)
        deep_val = T.tensor(P.bench_gain_deep, device=dev, dtype=T.float32)
        bench_gain_val = sel(c["base_min"] >= 12.0,
                             rot_val.expand_as(c["base_min"]),
                             deep_val.expand_as(c["base_min"]))
        bench_gain = bench_gain_val[None, :] * b * c["team_blow"]

        starter_mask = c["starters"] > 0.5
        mult = sel(starter_mask.expand(S, -1),
                   1.0 - starter_loss,
                   1.0 + bench_gain)
        mult = mult * (1.0 + 0.10 * ot[:, c["g_idx"]])

        # minutes noise
        sig_m = c["sig_m"]
        mult = mult * T.exp(sig_m * rnd(S, c["N"]) - sig_m ** 2 / 2.0)

        # injury shock
        hurt_mask = urand(S, c["N"]) < c["hurt_p"][None, :]
        hurt_amt = 0.15 + urand(S, c["N"]) * 0.40
        mult = mult * sel(hurt_mask, hurt_amt, T.ones_like(hurt_amt))

        minutes = T.clamp(c["base_min"][None, :] * mult, 0.0, 46.0)

        # ---- Gaussian Copula
        L_stat = c["L_stat"]
        z_base = rnd(S, c["N"], 5)
        z_corr = T.matmul(z_base, L_stat.T)          # (S, N, 5)
        # weighted sum over the 5 stats -> (S, N)
        z = (z_corr * c["stat_weights"][None, :, :]).sum(dim=2)

        # pair correlations
        for members_t, L_t in c["pair_blocks"]:
            try:
                z_members = z.index_select(1, members_t)
                z_corr_block = z_members @ L_t.T
                z = z.scatter(1, members_t.unsqueeze(0).expand(S, -1), z_corr_block)
            except Exception:
                z_np = z.cpu().numpy()
                m_np = members_t.cpu().numpy()
                L_np = L_t.cpu().numpy()
                z_np[:, m_np] = z_np[:, m_np] @ L_np.T
                z = T.from_numpy(z_np).to(dev)

        # usage shock with team demeaning
        usage = rnd(S, c["N"]) * P.usage_sd
        weighted = usage * c["w"][None, :]
        team_mean = (weighted @ c["onehot"]) / T.clamp(c["team_w"], min=1e-9)[None, :]
        usage = usage - team_mean[:, c["t_idx"]]

        # hot / bust
        hot_mask = urand(S, c["N"]) < c["hot_p"][None, :]
        hot_amt = 0.10 + urand(S, c["N"]) * 0.25
        hot = sel(hot_mask, hot_amt, T.zeros_like(hot_amt))

        bust_mask = urand(S, c["N"]) < c["bust_p"][None, :]
        bust_amt = T.log(urand(S, c["N"]) * 0.35 + 0.25)
        bust = sel(bust_mask, bust_amt, T.zeros_like(bust_amt))

        # ---- combine
        sig_e_t = c["sig_e"]
        if float(getattr(P, "corr_game_mult", 1.0)) != 1.0 or float(getattr(P, "corr_team_mult", 1.0)) != 1.0:   # nov 29
            import new_1 as _n1
            gsd = (game_sd * c["game_mult"].cpu().numpy() * c["total_scale"].cpu().numpy().reshape(-1))[c["g_idx"].cpu().numpy()]
            se = _n1._corr_sig_e(P, c["sig_e"].cpu().numpy(), c["stat_weights"].cpu().numpy(),
                                  (c["L_stat"].cpu().numpy() @ c["L_stat"].cpu().numpy().T).astype(np.float64), gsd, P.team_sd)
            sig_e_t = T.as_tensor(se, dtype=T.float32, device=dev)
            game_factor = game_factor * float(getattr(P, "corr_game_mult", 1.0))
            team_eff = team_eff * float(getattr(P, "corr_team_mult", 1.0))
        log_eff = (sig_e_t[None, :] * z
                   + game_factor[:, c["g_idx"]]
                   + team_eff[:, c["t_idx"]]
                   + usage + hot + bust)

        sims_t = minutes * c["fpm"][None, :] * T.exp(log_eff)
        sims_t = T.clamp(sims_t, min=0.0)

        # ---- team scores (display only, not used for scoring)
        margin_np = margin_a.cpu().numpy()
        total_dev_np = total_dev.cpu().numpy()
        ot_np = ot.cpu().numpy()
        game_total_np = self.pool.game_total
        team_scores_np = np.zeros((S, c["G"], 2), dtype=np.float32)
        srng = np.random.default_rng(int(seed) if seed is not None else 0)
        for g in range(c["G"]):
            vg = game_total_np[g] + total_dev_np[:, g]
            ta = (vg + margin_np[:, g]) / 2.0 + ot_np[:, g] * srng.uniform(6, 14, S)
            tb = (vg - margin_np[:, g]) / 2.0 + ot_np[:, g] * srng.uniform(6, 14, S)
            team_scores_np[:, g, 0] = ta
            team_scores_np[:, g, 1] = tb

        # ---- transfer back + projection anchoring (matches CPU path exactly)
        sims_np = sims_t.cpu().numpy().astype(np.float32)
        game_factor_np = game_factor.cpu().numpy().astype(np.float32)
        ot_bool = ot.cpu().numpy().astype(bool)
        starters_np = self._cache["starters"].cpu().numpy()[0].astype(bool)

        proj_np = self._cache["proj_np"]
        sim_mean = sims_np.mean(0)
        sims_np *= (proj_np / np.maximum(sim_mean, 1e-6))[None, :]
        sims_np = sims_np.astype(np.float32)

        log(f"Simulated {S:,} slates x {c['N']} players (GPU: "
            f"{self._torch.__name__ if False else 'DirectML device ' + str(self.device_id)})")

        return SimResult(
            sims=sims_np,
            game_factor=game_factor_np,
            starters=starters_np,
            team_scores=team_scores_np,
            game_totals=(team_scores_np[:, :, 0] + team_scores_np[:, :, 1]).astype(np.float32),
            game_margins=(team_scores_np[:, :, 0] - team_scores_np[:, :, 1]).astype(np.float32),
            overtime_flags=ot_bool,
        )