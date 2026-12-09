import torch
import numpy as np
import new_1 as opt
from nba_news import name_key
import math

class VectorizedPBPEngine:
    def __init__(self, pool, rng, profiles=None, params=None, device="cpu"):
        self.pool = pool
        self.rng = rng
        self.profiles = profiles or {}
        self.params = params or opt.SimParams()
        self.device = torch.device(device)
        
        self.players = pool.all_players()
        self.N = len(self.players)
        self.T = len(pool.team_names)
        self.G = len(pool.game_teams)
        
        self.proj = torch.tensor(pool.array("projection"), dtype=torch.float32, device=self.device)
        base_min = np.array([p.minutes if p.minutes > 0 else opt.estimate_minutes(p.projection) for p in self.players])
        self.base_min = torch.tensor(base_min, dtype=torch.float32, device=self.device)
        self.sigma_m = torch.tensor(
            [
                getattr(p, "sigma_m", None)
                if getattr(p, "sigma_m", None) is not None
                else 0.15
                for p in self.players
            ],
            dtype=torch.float32,
            device=self.device
        )

        self.game_total = torch.tensor(pool.game_total, dtype=torch.float32, device=self.device)
        self.game_margin = torch.tensor(pool.game_margin, dtype=torch.float32, device=self.device)
        
        # FIX 1: Move team_idx tensor to the device
        team_idx_tensor = torch.tensor(pool.team_idx, dtype=torch.long, device=self.device)
        self.starter_mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        for t in range(self.T):
            members = torch.where(team_idx_tensor == t)[0]
            top5 = members[torch.argsort(self.base_min[members], descending=True)[:5]]
            self.starter_mask[top5] = True
        
        L = {"usg": 0.20, "r3": 0.35, "fg2": 0.52, "fg3": 0.36, "ft": 0.78, "ast": 0.15, "oreb": 0.06, "dreb": 0.10, "stl": 0.015, "blk": 0.02, "tov": 0.10, "pf": 0.10}

        u, r3, fg2, fg3, ft, ast, oreb, dreb, stl, blk, tov, pf = ([] for _ in range(12))
        for p in self.players:
            prof = self.profiles.get(name_key(p.name), {})
            def safe(key, fallback):
                val = prof.get(key, fallback)
                if val is None or math.isnan(val) or val < 0: return fallback
                if ("rate" in key or "usg" in key or key in ("r3", "fg2", "fg3", "ft")) and val > 1.0: return fallback
                return float(val)

            u.append(safe("usg", L["usg"]))
            r3.append(safe("r3", L["r3"]))
            fg2.append(safe("fg2", L["fg2"]))
            fg3.append(safe("fg3", L["fg3"]))
            ft.append(safe("ft", L["ft"]))
            ast.append(safe("ast_rate", L["ast"]))
            oreb.append(safe("oreb_rate", L["oreb"]))
            dreb.append(safe("dreb_rate", L["dreb"]))
            stl.append(safe("stl_rate", L["stl"]))
            blk.append(safe("blk_rate", L["blk"]))
            tov.append(safe("tov_frac", L["tov"]))
            pf.append(safe("pf_rate", L["pf"]))

        self.usage = torch.tensor(u, dtype=torch.float32, device=self.device)
        self.r3 = torch.tensor(r3, dtype=torch.float32, device=self.device)
        self.fg2 = torch.tensor(fg2, dtype=torch.float32, device=self.device)
        self.fg3 = torch.tensor(fg3, dtype=torch.float32, device=self.device)
        self.ft = torch.tensor(ft, dtype=torch.float32, device=self.device)
        self.ast_rate = torch.tensor(ast, dtype=torch.float32, device=self.device)
        self.oreb_rate = torch.tensor(oreb, dtype=torch.float32, device=self.device)
        self.dreb_rate = torch.tensor(dreb, dtype=torch.float32, device=self.device)
        self.stl_rate = torch.tensor(stl, dtype=torch.float32, device=self.device)
        self.blk_rate = torch.tensor(blk, dtype=torch.float32, device=self.device)
        self.tov_rate = torch.tensor(tov, dtype=torch.float32, device=self.device)
        self.pf_rate = torch.tensor(pf, dtype=torch.float32, device=self.device)
        
        self.team_idx = torch.tensor(pool.team_idx, dtype=torch.long, device=self.device)
        self.opp_idx = torch.zeros(self.N, dtype=torch.long, device=self.device)
        for g, members in enumerate(pool.game_teams):
            t0 = pool.team_names.index(members[0])
            t1 = pool.team_names.index(members[1]) if len(members) > 1 else t0
            for i, p in enumerate(self.players):
                if p.team == members[0]: self.opp_idx[i] = t1
                elif p.team == members[1]: self.opp_idx[i] = t0

    def _simulate_segment(self, S, team_scores, sim_pace, on_court, pts, reb, ast, stl, blk, tov, fouls, minutes, seg, max_poss):
        if seg < 12:
            target_min = self.base_min * ((seg + 1) * 4.0 / 48.0)
        else:
            target_min = self.base_min * (1.0 + (seg - 11) * (5.0 / 48.0))
            
        target_min = target_min * torch.exp(torch.randn_like(target_min) * self.sigma_m - 0.5 * self.sigma_m**2)
        owed = target_min.unsqueeze(0) - minutes
        priority = owed + torch.randn_like(owed) * 2.0 - (fouls * 15.0)
        
        if seg >= 8 and seg < 12:
            for t in range(self.T):
                opp_team = self.opp_idx[torch.where(self.team_idx == t)[0][0]]
                margin = team_scores[:, t] - team_scores[:, opp_team]
                blowout = torch.abs(margin) > 18
                priority[:, (self.team_idx == t) & self.starter_mask] -= (blowout.float() * 50.0).unsqueeze(1)

        new_on_court = torch.zeros_like(on_court)
        for t in range(self.T):
            members = torch.where(self.team_idx == t)[0]
            mask = (fouls[:, members] < 6.0).float()
            priority_masked = priority[:, members] + (mask - 1.0) * 9999.0
            top5_idx = torch.topk(priority_masked, 5, dim=1).indices
            batch_idx = torch.arange(S, device=self.device).unsqueeze(1).expand(-1, 5)
            new_on_court[batch_idx, members[top5_idx]] = True
        on_court = new_on_court
        
        if seg < 12:
            minutes = minutes + (on_court.float() * 4.0)
            
        team_masks = [(on_court & (self.team_idx == t).unsqueeze(0)) for t in range(self.T)]
        stacked_masks = torch.stack(team_masks, dim=0).float()
        opp_masks = [(on_court & (self.opp_idx == t).unsqueeze(0)) for t in range(self.T)]
        stacked_opp = torch.stack(opp_masks, dim=0).float()

        poss_target = (max_poss * sim_pace).long().unsqueeze(1)

        poss_mask = (
            torch.arange(max_poss, device=self.device)
            .unsqueeze(0)
            .expand(S, -1)
        ) < poss_target
                
        for p_idx in range(max_poss):
            active_poss = (
                poss_mask[:, p_idx]
                .unsqueeze(0)
                .unsqueeze(-1)
                .expand(self.T, -1, 1)
            )
            if not active_poss.any(): continue

            # TURNOVERS
            tov_weights = self.tov_rate.unsqueeze(0).unsqueeze(0) * stacked_masks
            p_tov = (
                tov_weights.sum(dim=2, keepdim=True)
                * active_poss.float()
            ).float()
            is_tov = torch.rand_like(p_tov) < p_tov
            
            if is_tov.any():
                tov_probs = (tov_weights + 1e-6) / torch.clamp((tov_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                # FIX 2: Use reshape instead of view for DirectML contiguity
                tov_idx = torch.multinomial(tov_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                stl_weights = self.stl_rate.unsqueeze(0).unsqueeze(0) * stacked_opp
                stl_probs = (stl_weights + 1e-6) / torch.clamp((stl_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                stl_idx = torch.multinomial(stl_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                
                tov_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                tov_delta.scatter_(2, tov_idx, is_tov.float())
                tov = tov + tov_delta.sum(dim=0)
                
                stl_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                stl_delta.scatter_(2, stl_idx, is_tov.float())
                stl = stl + stl_delta.sum(dim=0)

            # OREB Loop
            active_putback = active_poss.logical_and(~is_tov)
            for putback in range(3):
                if not active_putback.any(): break
                
                shot_weights = self.usage.unsqueeze(0).unsqueeze(0) * stacked_masks
                shot_probs = (shot_weights + 1e-6) / torch.clamp((shot_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                shooter_idx = torch.multinomial(shot_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                
                r3_attr = self.r3[shooter_idx]
                is_three = torch.rand_like(r3_attr) < r3_attr
                
                fg2_attr = self.fg2[shooter_idx]
                fg3_attr = self.fg3[shooter_idx]
                make_prob = torch.where(is_three, fg3_attr, fg2_attr)
                
                team_blk_threat = (self.blk_rate.unsqueeze(0).unsqueeze(0) * stacked_opp).sum(dim=2, keepdim=True)
                p_block = torch.clamp(team_blk_threat * 0.08, max=0.25)
                is_blk = (torch.rand_like(p_block) < p_block) & active_putback
                
                made = torch.zeros_like(is_blk)
                if is_blk.any():
                    blk_weights = self.blk_rate.unsqueeze(0).unsqueeze(0) * stacked_opp
                    blk_probs = (blk_weights + 1e-6) / torch.clamp((blk_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                    blk_idx = torch.multinomial(blk_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                    
                    blk_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                    blk_delta.scatter_(2, blk_idx, is_blk.float())
                    blk = blk + blk_delta.sum(dim=0)

                def_foul_threat = (self.pf_rate.unsqueeze(0).unsqueeze(0) * stacked_opp).sum(dim=2, keepdim=True)
                p_shoot_foul = torch.clamp(def_foul_threat * 0.05, max=0.15)
                is_foul = (~is_blk) & (torch.rand_like(p_shoot_foul) < p_shoot_foul) & active_putback
                
                if is_foul.any():
                    foul_weights = self.pf_rate.unsqueeze(0).unsqueeze(0) * stacked_opp
                    foul_probs = (foul_weights + 1e-6) / torch.clamp((foul_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                    foul_idx = torch.multinomial(foul_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                    
                    foul_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                    foul_delta.scatter_(2, foul_idx, is_foul.float())
                    fouls = fouls + foul_delta.sum(dim=0)
                    
                    n_ft = torch.where(is_three, 3.0, 2.0) * is_foul.float()
                    ft_pct = self.ft[shooter_idx]
                    
                    ft_made = torch.zeros_like(ft_pct)
                    for i in range(3):
                        shot_mask = (n_ft > i).float()
                        ft_made += (torch.rand_like(ft_pct) < ft_pct).float() * shot_mask
                    
                    pts_delta_ft = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                    pts_delta_ft.scatter_(2, shooter_idx, ft_made.float())
                    pts = pts + pts_delta_ft.sum(dim=0)
                    ft_team_pts = pts_delta_ft.sum(dim=2)

                    for t in range(self.T):
                        team_scores[:, t] += ft_team_pts[t]
                    is_blk = is_blk | is_foul
                    made = made | (is_three & (ft_made == 3.0)) | (~is_three & (ft_made == 2.0))

                shot_made = (torch.rand_like(make_prob) < make_prob) & ~is_blk & active_putback
                made = made | shot_made
                
                points = (torch.where(is_three, 3.0, 2.0).float() * shot_made.float()).float()
                pts_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                pts_delta.scatter_(2, shooter_idx, points)
                pts = pts + pts_delta.sum(dim=0)
                
                pts_by_team = pts_delta.sum(dim=2)
                for t in range(self.T):
                    team_scores[:, t] += pts_by_team[t]

                is_ast = (made.float() * (torch.rand_like(made.float()) < 0.60)).float()
                if is_ast.any():
                    ast_weights = self.ast_rate.unsqueeze(0).unsqueeze(0) * stacked_masks
                    ast_weights.scatter_(2, shooter_idx, 0.0)
                    ast_sums = ast_weights.sum(dim=2, keepdim=True)
                    ast_probs = torch.where(ast_sums > 1e-6, ast_weights / ast_sums, torch.ones_like(ast_weights) / self.N)
                    ast_idx = torch.multinomial(ast_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                    
                    ast_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                    ast_delta.scatter_(2, ast_idx, is_ast.float())
                    ast = ast + ast_delta.sum(dim=0)

                miss_mask = (~made).float() * active_putback.float()
                if miss_mask.any():
                    off_oreb_str = (self.oreb_rate.unsqueeze(0).unsqueeze(0) * stacked_masks).sum(dim=2, keepdim=True)
                    def_dreb_str = (self.dreb_rate.unsqueeze(0).unsqueeze(0) * stacked_opp).sum(dim=2, keepdim=True)
                    p_oreb = off_oreb_str / (off_oreb_str + def_dreb_str + 1e-6)
                    
                    is_oreb = (torch.rand_like(p_oreb) < p_oreb) & (miss_mask > 0.5)
                    active_putback = active_putback & is_oreb
                    
                    oreb_weights = self.oreb_rate.unsqueeze(0).unsqueeze(0) * stacked_masks
                    oreb_probs = (oreb_weights + 1e-6) / torch.clamp((oreb_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                    oreb_idx = torch.multinomial(oreb_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                    reb_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                    oreb_src = (miss_mask * is_oreb.float()).reshape(self.T, S, 1)

                    reb_delta.scatter_(
                        2,
                        oreb_idx,
                        oreb_src.float()
                    )
                    reb = reb + reb_delta.sum(dim=0)
                    
                    dreb_weights = self.dreb_rate.unsqueeze(0).unsqueeze(0) * stacked_opp
                    dreb_probs = (dreb_weights + 1e-6) / torch.clamp((dreb_weights + 1e-6).sum(dim=2, keepdim=True), min=1e-6)
                    dreb_idx = torch.multinomial(dreb_probs.reshape(-1, self.N), 1).reshape(self.T, S, 1)
                    dreb_delta = torch.zeros((self.T, S, self.N), dtype=torch.float32, device=self.device)
                    dreb_src = (
                        miss_mask *
                        (~is_oreb).float()
                    ).reshape(self.T, S, 1)

                    dreb_delta.scatter_(
                        2,
                        dreb_idx,
                        dreb_src.float()
                    )
                    reb = reb + dreb_delta.sum(dim=0)
                    
        return on_court, minutes, pts, reb, ast, stl, blk, tov, fouls, team_scores

    def run(self, S, log=print, stop=None):
        log(f"Ultimate PBP starting on {self.device} for {S} sims...")
        
        pts = torch.zeros((S, self.N), device=self.device)
        reb = torch.zeros((S, self.N), device=self.device)
        ast = torch.zeros((S, self.N), device=self.device)
        stl = torch.zeros((S, self.N), device=self.device)
        blk = torch.zeros((S, self.N), device=self.device)
        tov = torch.zeros((S, self.N), device=self.device)
        fouls = torch.zeros((S, self.N), device=self.device)
        minutes = torch.zeros((S, self.N), device=self.device)
        
        team_scores = torch.zeros((S, self.T), device=self.device)

        on_court = torch.zeros((S, self.N), dtype=torch.bool, device=self.device)
        for t in range(self.T):
            members = torch.where(self.team_idx == t)[0]
            top5 = members[torch.argsort(self.base_min[members], descending=True)[:5]]
            on_court[:, top5] = True

        sim_pace = (self.game_total.unsqueeze(0) + torch.randn((S, self.G), device=self.device) * 15.0) / 225.0
        sim_pace = torch.clamp(sim_pace, 0.85, 1.20).mean(dim=1) 
        
        max_poss_per_seg = 30
        for seg in range(12):
            if stop and stop.is_set(): raise opt.StopRequested()
            on_court, minutes, pts, reb, ast, stl, blk, tov, fouls, team_scores = self._simulate_segment(
                S, team_scores, sim_pace, on_court, pts, reb, ast, stl, blk, tov, fouls, minutes, seg, max_poss_per_seg
            )

        ot_count = 0
        tie_mask = torch.zeros(S, dtype=torch.bool, device=self.device)
        for g, members in enumerate(self.pool.game_teams):
            t0 = self.pool.team_names.index(members[0])
            t1 = self.pool.team_names.index(members[1]) if len(members) > 1 else t0
            tie_mask |= (torch.abs(team_scores[:, t0] - team_scores[:, t1]) < 0.5)
            
        while tie_mask.any() and ot_count < 4:
            ot_count += 1
            on_court, minutes, pts, reb, ast, stl, blk, tov, fouls, team_scores = self._simulate_segment(
                S, team_scores, sim_pace, on_court, pts, reb, ast, stl, blk, tov, fouls, minutes, 12 + ot_count, max_poss_per_seg
            )
            tie_mask = torch.zeros(S, dtype=torch.bool, device=self.device)
            for g, members in enumerate(self.pool.game_teams):
                t0 = self.pool.team_names.index(members[0])
                t1 = self.pool.team_names.index(members[1]) if len(members) > 1 else t0
                tie_mask |= (torch.abs(team_scores[:, t0] - team_scores[:, t1]) < 0.5)

        fp = pts + (reb * 1.2) + (ast * 1.5) + (stl * 3.0) + (blk * 3.0) - tov
        mean_fp = fp.mean(dim=0)
        anchor = self.proj / torch.clamp(mean_fp, min=1e-6)
        fp = fp * (anchor ** 0.5).unsqueeze(0)
        
        log("Ultimate PBP complete.")
        
        ts_array = torch.zeros((S, self.G, 2), dtype=torch.float32, device=self.device)
        for g, members in enumerate(self.pool.game_teams):
            t0 = self.pool.team_names.index(members[0])
            t1 = self.pool.team_names.index(members[1]) if len(members) > 1 else t0
            ts_array[:, g, 0] = team_scores[:, t0]
            ts_array[:, g, 1] = team_scores[:, t1] if t1 != t0 else 0.0

        return opt.SimResult(
            sims=fp.cpu().numpy().astype(np.float32),
            game_factor=np.zeros((S, self.G), dtype=np.float32),
            starters=self.starter_mask.cpu().numpy(),
            team_scores=ts_array.cpu().numpy(),
            game_totals=(ts_array[:, :, 0] + ts_array[:, :, 1]).cpu().numpy(),
            game_margins=(ts_array[:, :, 0] - ts_array[:, :, 1]).cpu().numpy(),
            overtime_flags=np.ones((S, self.G), dtype=bool) if ot_count > 0 else np.zeros((S, self.G), dtype=bool),
        )