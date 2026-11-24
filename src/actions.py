"""
Ejecutor Dual Terran V2 (Macro [28] + Micro [12]) para StarCraft II (python-sc2).
Cada acción se ejecuta limpiamente sobre la coordenada espacial (gx, gy) predicha por
el heatmap 32x32 correspondiente, sin reglas de fallback encadenadas que oculten errores.
"""

from typing import Dict, Optional
import numpy as np

from .config import ID_TO_MACRO, ID_TO_MICRO
from .features import _can_fit_addon, get_playable_bounds, grid_to_world, world_to_grid


class TerranActionExecutorV2:
    """Traduce (macro_id, macro_xy) y (micro_id, micro_xy) en comandos reales de python-sc2."""

    def __init__(self):
        self.scout_worker_tag: Optional[int] = None
        self.build_attempts: int = 0
        self.build_failures: int = 0
        self.spatial_snap_dist_sum: float = 0.0
        self.spatial_snap_count: int = 0

    def record_snap(self, gx: int, gy: int, pos, bounds) -> float:
        """Registra la distancia en celdas 32x32 entre (gx, gy) predicha y la entidad elegida."""
        target_pos = getattr(pos, "position", pos)
        pgx, pgy = world_to_grid(target_pos, bounds)
        dist = float(np.hypot(float(pgx - gx), float(pgy - gy)))
        self.spatial_snap_dist_sum += dist
        self.spatial_snap_count += 1
        return dist

    def get_metrics(self) -> Dict[str, float]:
        return {
            "build_fail_rate": (
                float(self.build_failures) / float(self.build_attempts)
                if self.build_attempts > 0
                else 0.0
            ),
            "spatial_snap_dist_cells": (
                float(self.spatial_snap_dist_sum) / float(self.spatial_snap_count)
                if self.spatial_snap_count > 0
                else 0.0
            ),
            "build_attempts": float(self.build_attempts),
            "build_failures": float(self.build_failures),
            "spatial_snap_count": float(self.spatial_snap_count),
        }

    async def _attempt_build(self, bot, unit_type, **kwargs) -> bool:
        self.build_attempts += 1
        try:
            ok = await bot.build(unit_type, **kwargs)
        except Exception:
            self.build_failures += 1
            raise
        if not ok:
            self.build_failures += 1
            return False
        return True

    def _to_point2(self, bot, gx: int, gy: int):
        from sc2.position import Point2

        bounds = get_playable_bounds(bot.game_info)
        wx, wy = grid_to_world(gx, gy, bounds)
        return Point2((wx, wy))

    async def execute_step(
        self,
        bot,
        macro_id: int,
        macro_gx: int,
        macro_gy: int,
        micro_id: int,
        micro_gx: int,
        micro_gy: int,
    ):
        await self.execute_macro(bot, macro_id, macro_gx, macro_gy)
        await self.execute_micro(bot, micro_id, micro_gx, micro_gy)

    async def execute_macro(self, bot, macro_id: int, gx: int, gy: int):
        from sc2.ids.ability_id import AbilityId
        from sc2.ids.unit_typeid import UnitTypeId
        from sc2.ids.upgrade_id import UpgradeId

        act = ID_TO_MACRO.get(int(macro_id), "MACRO_NO_OP")
        if act == "MACRO_NO_OP":
            return

        target_pt = self._to_point2(bot, gx, gy)
        bounds = get_playable_bounds(bot.game_info)

        # [01] ASSIGN_MINERALS
        if act == "ASSIGN_MINERALS":
            await bot.distribute_workers()

        # [02] ASSIGN_GAS (no espacial)
        elif act == "ASSIGN_GAS":
            gas_tags = {g.tag for g in bot.gas_buildings}
            for gas_b in bot.gas_buildings.ready:
                if gas_b.assigned_harvesters < gas_b.ideal_harvesters and bot.workers:
                    non_gas_workers = [
                        w for w in bot.workers
                        if not w.is_carrying_vespene and getattr(w, "order_target", None) not in gas_tags
                    ]
                    if non_gas_workers:
                        w = min(non_gas_workers, key=lambda worker: worker.distance_to(gas_b))
                        w.gather(gas_b)
                        break

        # [03] TRAIN_SCV (no espacial)
        elif act == "TRAIN_SCV":
            if bot.can_afford(UnitTypeId.SCV):
                for th in bot.townhalls.ready:
                    if len(th.orders) < 2 and all(
                        o.ability.id == AbilityId.COMMANDCENTERTRAIN_SCV for o in th.orders
                    ):
                        th.train(UnitTypeId.SCV)
                        break

        # [04] BUILD_SUPPLY_DEPOT
        elif act == "BUILD_SUPPLY_DEPOT":
            if bot.supply_cap < 200 and bot.can_afford(UnitTypeId.SUPPLYDEPOT):
                await self._attempt_build(bot, UnitTypeId.SUPPLYDEPOT, near=target_pt)

        # [05] BUILD_REFINERY
        elif act == "BUILD_REFINERY":
            if bot.can_afford(UnitTypeId.REFINERY) and bot.townhalls.ready:
                candidates = []
                for th in bot.townhalls.ready:
                    for vg in bot.vespene_geyser.closer_than(10.0, th):
                        if not bot.gas_buildings.closer_than(1.0, vg):
                            candidates.append(vg)
                self.build_attempts += 1
                if candidates:
                    chosen = min(candidates, key=lambda v: v.position.distance_to(target_pt))
                    self.record_snap(gx, gy, chosen.position, bounds)
                    w = bot.select_build_worker(chosen.position)
                    if w:
                        w.build_gas(chosen)
                    else:
                        self.build_failures += 1
                else:
                    self.build_failures += 1

        # [06] BUILD_COMMAND_CENTER
        elif act == "BUILD_COMMAND_CENTER":
            if bot.can_afford(UnitTypeId.COMMANDCENTER):
                all_s = bot.structures + bot.enemy_structures
                free_exps = [
                    loc for loc in bot.expansion_locations_list
                    if not all_s.closer_than(6.0, loc)
                ]
                if free_exps:
                    chosen = min(free_exps, key=lambda loc: loc.distance_to(target_pt))
                    self.record_snap(gx, gy, chosen, bounds)
                    await self._attempt_build(
                        bot,
                        UnitTypeId.COMMANDCENTER,
                        near=chosen,
                        max_distance=6,
                        random_alternative=False,
                        placement_step=1,
                    )

        # [07..13] Construcción de estructuras Terran en coordenada (gx, gy)
        elif act == "BUILD_BARRACKS":
            if bot.can_afford(UnitTypeId.BARRACKS):
                await self._attempt_build(bot, UnitTypeId.BARRACKS, near=target_pt)

        elif act == "BUILD_FACTORY":
            if bot.can_afford(UnitTypeId.FACTORY):
                await self._attempt_build(bot, UnitTypeId.FACTORY, near=target_pt)

        elif act == "BUILD_STARPORT":
            if bot.can_afford(UnitTypeId.STARPORT):
                await self._attempt_build(bot, UnitTypeId.STARPORT, near=target_pt)

        elif act == "BUILD_ENGINEERING_BAY":
            if bot.can_afford(UnitTypeId.ENGINEERINGBAY):
                await self._attempt_build(bot, UnitTypeId.ENGINEERINGBAY, near=target_pt)

        elif act == "BUILD_ARMORY":
            if bot.can_afford(UnitTypeId.ARMORY):
                await self._attempt_build(bot, UnitTypeId.ARMORY, near=target_pt)

        elif act == "BUILD_BUNKER":
            if bot.can_afford(UnitTypeId.BUNKER):
                await self._attempt_build(bot, UnitTypeId.BUNKER, near=target_pt)

        elif act == "BUILD_MISSILE_TURRET":
            if bot.can_afford(UnitTypeId.MISSILETURRET):
                await self._attempt_build(bot, UnitTypeId.MISSILETURRET, near=target_pt)

        # [14] UPGRADE_ORBITAL_COMMAND
        elif act == "UPGRADE_ORBITAL_COMMAND":
            ccs = bot.townhalls(UnitTypeId.COMMANDCENTER).ready.idle
            if ccs and bot.can_afford(UnitTypeId.ORBITALCOMMAND):
                chosen_cc = ccs.closest_to(target_pt)
                self.record_snap(gx, gy, chosen_cc.position, bounds)
                chosen_cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND)

        # [15] BUILD_ADDON_TECHLAB
        elif act == "BUILD_ADDON_TECHLAB":
            candidates = [
                b for b in bot.structures({UnitTypeId.BARRACKS, UnitTypeId.FACTORY, UnitTypeId.STARPORT}).ready.idle
                if not b.has_add_on and _can_fit_addon(bot, b)
            ]
            if candidates:
                b = min(candidates, key=lambda s: s.distance_to(target_pt))
                addon_type = (
                    UnitTypeId.BARRACKSTECHLAB if b.type_id == UnitTypeId.BARRACKS
                    else (UnitTypeId.FACTORYTECHLAB if b.type_id == UnitTypeId.FACTORY else UnitTypeId.STARPORTTECHLAB)
                )
                if bot.can_afford(addon_type):
                    self.record_snap(gx, gy, b.position, bounds)
                    b.build(addon_type)

        # [16] BUILD_ADDON_REACTOR
        elif act == "BUILD_ADDON_REACTOR":
            candidates = [
                b for b in bot.structures({UnitTypeId.BARRACKS, UnitTypeId.FACTORY, UnitTypeId.STARPORT}).ready.idle
                if not b.has_add_on and _can_fit_addon(bot, b)
            ]
            if candidates:
                b = min(candidates, key=lambda s: s.distance_to(target_pt))
                addon_type = (
                    UnitTypeId.BARRACKSREACTOR if b.type_id == UnitTypeId.BARRACKS
                    else (UnitTypeId.FACTORYREACTOR if b.type_id == UnitTypeId.FACTORY else UnitTypeId.STARPORTREACTOR)
                )
                if bot.can_afford(addon_type):
                    self.record_snap(gx, gy, b.position, bounds)
                    b.build(addon_type)

        # [17] CALLDOWN_MULE
        elif act == "CALLDOWN_MULE":
            if bot.mineral_field:
                for oc in bot.townhalls(UnitTypeId.ORBITALCOMMAND).ready:
                    if oc.energy >= 50:
                        mf = bot.mineral_field.closest_to(target_pt)
                        self.record_snap(gx, gy, mf.position, bounds)
                        oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, mf)
                        break

        # [18..25] Producción de unidades Terran
        elif act == "TRAIN_MARINE":
            for rax in bot.structures(UnitTypeId.BARRACKS).ready:
                cap = 2 if getattr(rax, "has_reactor", False) else 1
                if len(rax.orders) < cap and bot.can_afford(UnitTypeId.MARINE):
                    rax.train(UnitTypeId.MARINE)
                    break

        elif act == "TRAIN_MARAUDER":
            for rax in bot.structures(UnitTypeId.BARRACKS).ready:
                if getattr(rax, "has_techlab", False) and len(rax.orders) < 1 and bot.can_afford(UnitTypeId.MARAUDER):
                    rax.train(UnitTypeId.MARAUDER)
                    break

        elif act == "TRAIN_REAPER":
            for rax in bot.structures(UnitTypeId.BARRACKS).ready:
                if len(rax.orders) < 1 and bot.can_afford(UnitTypeId.REAPER):
                    rax.train(UnitTypeId.REAPER)
                    break

        elif act == "TRAIN_HELLION":
            for fac in bot.structures(UnitTypeId.FACTORY).ready:
                cap = 2 if getattr(fac, "has_reactor", False) else 1
                if len(fac.orders) < cap and bot.can_afford(UnitTypeId.HELLION):
                    fac.train(UnitTypeId.HELLION)
                    break

        elif act == "TRAIN_SIEGE_TANK":
            for fac in bot.structures(UnitTypeId.FACTORY).ready:
                if getattr(fac, "has_techlab", False) and len(fac.orders) < 1 and bot.can_afford(UnitTypeId.SIEGETANK):
                    fac.train(UnitTypeId.SIEGETANK)
                    break

        elif act == "TRAIN_THOR_OR_CYCLONE":
            has_armory = bot.structures(UnitTypeId.ARMORY).ready.exists
            for fac in bot.structures(UnitTypeId.FACTORY).ready:
                if getattr(fac, "has_techlab", False) and len(fac.orders) < 1:
                    if has_armory and bot.can_afford(UnitTypeId.THOR):
                        fac.train(UnitTypeId.THOR)
                        break
                    elif bot.can_afford(UnitTypeId.CYCLONE):
                        fac.train(UnitTypeId.CYCLONE)
                        break

        elif act == "TRAIN_MEDIVAC":
            for sp in bot.structures(UnitTypeId.STARPORT).ready:
                cap = 2 if getattr(sp, "has_reactor", False) else 1
                if len(sp.orders) < cap and bot.can_afford(UnitTypeId.MEDIVAC):
                    sp.train(UnitTypeId.MEDIVAC)
                    break

        elif act == "TRAIN_VIKING_OR_LIBERATOR":
            enemy_has_air = any(getattr(eu, "is_flying", False) for eu in bot.enemy_units)
            unit_choice = UnitTypeId.VIKINGFIGHTER if enemy_has_air else UnitTypeId.LIBERATOR
            for sp in bot.structures(UnitTypeId.STARPORT).ready:
                cap = 2 if getattr(sp, "has_reactor", False) else 1
                if len(sp.orders) < cap and bot.can_afford(unit_choice):
                    sp.train(unit_choice)
                    break

        # [26] RESEARCH_BIO_TECH
        elif act == "RESEARCH_BIO_TECH":
            for tl in bot.structures(UnitTypeId.BARRACKSTECHLAB).ready.idle:
                for upg in (UpgradeId.STIMPACK, UpgradeId.SHIELDWALL, UpgradeId.PUNISHERGRENADES):
                    if (
                        upg not in bot.state.upgrades
                        and bot.already_pending_upgrade(upg) == 0
                        and bot.can_afford(upg)
                    ):
                        tl.research(upg)
                        return

        # [27] RESEARCH_UPGRADES
        elif act == "RESEARCH_UPGRADES":
            has_armory = bot.structures(UnitTypeId.ARMORY).ready.exists
            for eb in bot.structures(UnitTypeId.ENGINEERINGBAY).ready.idle:
                for upg, prereq, needs_armory in (
                    (UpgradeId.TERRANINFANTRYWEAPONSLEVEL1, None, False),
                    (UpgradeId.TERRANINFANTRYARMORSLEVEL1, None, False),
                    (UpgradeId.TERRANINFANTRYWEAPONSLEVEL2, UpgradeId.TERRANINFANTRYWEAPONSLEVEL1, True),
                    (UpgradeId.TERRANINFANTRYARMORSLEVEL2, UpgradeId.TERRANINFANTRYARMORSLEVEL1, True),
                    (UpgradeId.TERRANINFANTRYWEAPONSLEVEL3, UpgradeId.TERRANINFANTRYWEAPONSLEVEL2, True),
                    (UpgradeId.TERRANINFANTRYARMORSLEVEL3, UpgradeId.TERRANINFANTRYARMORSLEVEL2, True),
                ):
                    if (
                        upg not in bot.state.upgrades
                        and bot.already_pending_upgrade(upg) == 0
                        and (prereq is None or prereq in bot.state.upgrades)
                        and (not needs_armory or has_armory)
                        and bot.can_afford(upg)
                    ):
                        eb.research(upg)
                        return
            for arm in bot.structures(UnitTypeId.ARMORY).ready.idle:
                for upg in (
                    UpgradeId.TERRANVEHICLEWEAPONSLEVEL1,
                    UpgradeId.TERRANVEHICLEANDSHIPARMORSLEVEL1,
                    UpgradeId.TERRANSHIPWEAPONSLEVEL1,
                ):
                    if (
                        upg not in bot.state.upgrades
                        and bot.already_pending_upgrade(upg) == 0
                        and bot.can_afford(upg)
                    ):
                        arm.research(upg)
                        return

    async def execute_micro(self, bot, micro_id: int, gx: int, gy: int):
        from sc2.ids.ability_id import AbilityId
        from sc2.ids.buff_id import BuffId
        from sc2.ids.unit_typeid import UnitTypeId

        act = ID_TO_MICRO.get(int(micro_id), "MICRO_NO_OP")
        if act == "MICRO_NO_OP":
            return

        target_pt = self._to_point2(bot, gx, gy)
        bounds = get_playable_bounds(bot.game_info)
        army = bot.units.exclude_type({UnitTypeId.SCV, UnitTypeId.MULE})

        # [01] SCOUT_WITH_SCV_OR_REAPER
        if act == "SCOUT_WITH_SCV_OR_REAPER":
            reapers = bot.units(UnitTypeId.REAPER)
            if reapers:
                reapers.closest_to(target_pt).move(target_pt)
            elif bot.workers:
                scout = bot.workers.find_by_tag(self.scout_worker_tag) if self.scout_worker_tag else None
                if scout is None:
                    scout = bot.workers.closest_to(target_pt)
                    self.scout_worker_tag = scout.tag
                if scout is not None:
                    scout.move(target_pt)

        # [02] SCANNER_SWEEP
        elif act == "SCANNER_SWEEP":
            for oc in bot.townhalls(UnitTypeId.ORBITALCOMMAND).ready:
                if oc.energy >= 50:
                    oc(AbilityId.SCANNERSWEEP_SCAN, target_pt)
                    break

        # [03] MOVE_ARMY
        elif act == "MOVE_ARMY":
            for u in army:
                if u.type_id != UnitTypeId.SIEGETANKSIEGED:
                    u.move(target_pt)

        # [04] ATTACK_MOVE_ARMY
        elif act == "ATTACK_MOVE_ARMY":
            non_med = army.exclude_type({UnitTypeId.MEDIVAC, UnitTypeId.SIEGETANKSIEGED})
            med_dest = non_med.center if non_med else target_pt
            for u in army:
                if u.type_id == UnitTypeId.MEDIVAC:
                    u.attack(med_dest)
                elif u.type_id != UnitTypeId.SIEGETANKSIEGED:
                    u.attack(target_pt)

        # [05] FOCUS_FIRE_AREA
        elif act == "FOCUS_FIRE_AREA":
            enemies = (bot.enemy_units + bot.enemy_structures).closer_than(12.0, target_pt)
            if enemies and army:
                target_enemy = enemies.closest_to(target_pt)
                self.record_snap(gx, gy, target_enemy.position, bounds)
                for u in army:
                    if u.type_id != UnitTypeId.MEDIVAC:
                        u.attack(target_enemy)
            else:
                for u in army:
                    if u.type_id != UnitTypeId.SIEGETANKSIEGED:
                        u.attack(target_pt)

        # [06] KITE_RETREAT_ARMY
        elif act == "KITE_RETREAT_ARMY":
            for u in army:
                if u.type_id == UnitTypeId.SIEGETANKSIEGED:
                    continue
                u.move(u.position.towards(target_pt, 5.5))

        # [07] USE_STIMPACK
        elif act == "USE_STIMPACK":
            for u in bot.units({UnitTypeId.MARINE, UnitTypeId.MARAUDER}):
                if u.health_percentage > 0.55 and not u.has_buff(BuffId.STIMPACK):
                    if bot.enemy_units and bot.enemy_units.closer_than(14.0, u):
                        ab = AbilityId.EFFECT_STIM_MARINE if u.type_id == UnitTypeId.MARINE else AbilityId.EFFECT_STIM_MARAUDER
                        u(ab)

        # [08] SIEGE_TANKS_AT_AREA
        elif act == "SIEGE_TANKS_AT_AREA":
            tanks = bot.units(UnitTypeId.SIEGETANK)
            for tank in (tanks.closer_than(16.0, target_pt) if tanks else []):
                tank(AbilityId.SIEGEMODE_SIEGEMODE)

        # [09] UNSIEGE_TANKS_TO_MOVE
        elif act == "UNSIEGE_TANKS_TO_MOVE":
            sieged = bot.units(UnitTypeId.SIEGETANKSIEGED)
            for tank in (sieged.closer_than(16.0, target_pt) if sieged else []):
                tank(AbilityId.UNSIEGE_UNSIEGE)

        # [10] REPAIR_WITH_SCV
        elif act == "REPAIR_WITH_SCV":
            damaged = [
                u for u in (bot.units + bot.structures)
                if u.is_mechanical and getattr(u, "is_ready", True) and u.health_percentage < 1.0
            ]
            if damaged and bot.workers:
                target_mech = min(damaged, key=lambda m: m.distance_to(target_pt))
                self.record_snap(gx, gy, target_mech.position, bounds)
                cand_workers = [w for w in bot.workers if w.tag != target_mech.tag]
                if cand_workers:
                    scv = min(cand_workers, key=lambda w: w.distance_to(target_mech))
                    scv.repair(target_mech)

        # [11] LOWER_OR_RAISE_DEPOTS
        elif act == "LOWER_OR_RAISE_DEPOTS":
            for d in bot.structures(UnitTypeId.SUPPLYDEPOT).ready:
                if not bot.enemy_units or not bot.enemy_units.closer_than(12.0, d):
                    d(AbilityId.MORPH_SUPPLYDEPOT_LOWER)
            for d in bot.structures(UnitTypeId.SUPPLYDEPOTLOWERED).ready:
                if bot.enemy_units and bot.enemy_units.closer_than(12.0, d):
                    d(AbilityId.MORPH_SUPPLYDEPOT_RAISE)
