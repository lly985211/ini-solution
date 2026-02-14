# -*- coding: utf-8 -*-
"""
最近邻(Nearest Neighbor) 初始解：普通卡车补给 Hub + 携带 2 架重载无人机的卡车执行配送
- 受灾点分 3 类：TRUCK(卡车可达)、DRONE1(单机可完成)、DRONE2(两机协同)
- 无时间窗；但引入“重要度权重 weight”和“维修(服务)时间 service_time”，用于最近邻选点的打分
- 无人机在卡车上充电：本脚本只做“单次任务能量/航程可行性”校核，不追踪电量随时间递减

输入数据（Excel/CSV）期望字段（大小写不敏感，支持常见别名）：
  NodeID, NodeType, Latitude, Longitude, Demand, Weight, ServiceTime, Mode
其中：
  NodeType: DEPOT / HUB / DEMAND
  Mode: TRUCK / DRONE1 / DRONE2（仅 DEMAND 有意义）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd


# =========================
# 1) 基础几何：Haversine 距离
# =========================
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """两点球面距离(km)。"""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# =========================
# 2) 节点 / 车辆 / 参数
# =========================
@dataclass(frozen=True)
class Node:
    node_id: int
    node_type: str        # DEPOT / HUB / DEMAND
    lat: float
    lon: float
    demand_kg: float = 0.0
    weight: float = 1.0        # 重要度权重（越大越重要）
    service_min: float = 0.0   # “维修/服务时间”(min)
    mode: str = "TRUCK"        # TRUCK / DRONE1 / DRONE2（仅对 DEMAND 有意义）

    def is_depot(self) -> bool:
        return self.node_type.upper() == "DEPOT"

    def is_hub(self) -> bool:
        return self.node_type.upper() == "HUB"

    def is_demand(self) -> bool:
        return self.node_type.upper() == "DEMAND"


@dataclass(frozen=True)
class DroneSpec:
    """
    无人机参数：按 DJI FC100 规格替换（这份代码给的是“可运行占位默认值”）。
    能耗模型：用“功率(载重线性) × 时间”实现单次任务能耗校核。
    """
    name: str = "DJI_FC100"
    max_payload_kg: float = 30.0
    cruise_speed_kmh: float = 60.0
    battery_wh: float = 3000.0
    usable_battery_frac: float = 0.90
    base_power_w: float = 1500.0
    power_per_kg_w: float = 25.0

    def power_w(self, payload_kg: float) -> float:
        return self.base_power_w + self.power_per_kg_w * max(0.0, payload_kg)

    def max_usable_wh(self) -> float:
        return self.battery_wh * self.usable_battery_frac


@dataclass(frozen=True)
class TruckSpec:
    name: str
    capacity_kg: float
    speed_kmh: float


@dataclass
class DroneMission:
    """一次无人机任务：从 anchor 发射 -> 受灾点 -> 回 anchor（简化为同点回收）。"""
    demand_node_id: int
    anchor_node_id: int
    required_drones: int          # 1 or 2
    payload_each_kg: float
    roundtrip_km: float
    flight_time_min: float
    energy_each_wh: float


@dataclass
class TruckRoute:
    truck_name: str
    stops: List[int]
    missions: List[DroneMission]
    total_travel_km: float = 0.0
    total_time_min: float = 0.0
    delivered_kg: float = 0.0


# =========================
# 3) 无人机单次任务可行性评估（能耗/续航约束）
# =========================
def drone_mission_eval(
    anchor: Node,
    demand: Node,
    required_drones: int,
    drone: DroneSpec,
    extra_service_min: float,
) -> Tuple[bool, float, float, float]:
    """返回 (feasible, roundtrip_km, flight_time_min, energy_each_wh)。"""
    if required_drones not in (1, 2):
        return (False, 0.0, 0.0, 0.0)

    total_payload = float(demand.demand_kg)
    if total_payload <= 0:
        return (True, 0.0, 0.0, 0.0)

    payload_each = total_payload if required_drones == 1 else total_payload / 2.0
    if payload_each > drone.max_payload_kg + 1e-9:
        return (False, 0.0, 0.0, 0.0)

    one_way_km = haversine_km(anchor.lat, anchor.lon, demand.lat, demand.lon)
    roundtrip_km = 2.0 * one_way_km

    flight_time_h = roundtrip_km / max(1e-9, drone.cruise_speed_kmh)
    flight_time_min = flight_time_h * 60.0 + max(0.0, extra_service_min)

    power_w = drone.power_w(payload_each)
    energy_each_wh = power_w * (flight_time_min / 60.0)

    feasible = energy_each_wh <= drone.max_usable_wh() + 1e-9
    return (feasible, roundtrip_km, flight_time_min, energy_each_wh)


# =========================
# 4) 读取数据：Excel/CSV -> Node 列表
# =========================
def load_nodes(path: str) -> List[Node]:
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")

    col_map = {
        "nodeid": "NodeID",
        "id": "NodeID",
        "nodetype": "NodeType",
        "type": "NodeType",
        "latitude": "Latitude",
        "lat": "Latitude",
        "longitude": "Longitude",
        "lon": "Longitude",
        "demand": "Demand",
        "demandkg": "Demand",
        "weight": "Weight",
        "priority": "Weight",
        "servicetime": "ServiceTime",
        "repairtime": "ServiceTime",
        "mode": "Mode",
        "servicemode": "Mode",
    }

    df2 = df.copy()
    df2.columns = [str(c).strip() for c in df2.columns]
    rename = {}
    for c in df2.columns:
        key = c.lower().replace(" ", "").replace("_", "")
        if key in col_map:
            rename[c] = col_map[key]
    df2 = df2.rename(columns=rename)

    required = ["NodeID", "NodeType", "Latitude", "Longitude"]
    for r in required:
        if r not in df2.columns:
            raise ValueError(f"缺少列 {r}，当前列={list(df2.columns)}")

    nodes: List[Node] = []
    for _, row in df2.iterrows():
        nid = int(row["NodeID"])
        ntype = str(row["NodeType"]).strip().upper()
        lat = float(row["Latitude"])
        lon = float(row["Longitude"])

        demand = float(row["Demand"]) if "Demand" in df2.columns and not pd.isna(row.get("Demand", None)) else 0.0
        weight = float(row["Weight"]) if "Weight" in df2.columns and not pd.isna(row.get("Weight", None)) else 1.0
        serv = float(row["ServiceTime"]) if "ServiceTime" in df2.columns and not pd.isna(row.get("ServiceTime", None)) else 0.0
        mode = str(row["Mode"]).strip().upper() if "Mode" in df2.columns and not pd.isna(row.get("Mode", None)) else "TRUCK"

        if ntype != "DEMAND":
            mode = "TRUCK"
            demand = 0.0

        nodes.append(Node(nid, ntype, lat, lon, demand, weight, serv, mode))
    return nodes


# =========================
# 5) 最近邻初始解
# =========================
class InitialSolutionBuilder:
    def __init__(
        self,
        nodes: List[Node],
        drone_truck_spec: TruckSpec,
        supply_truck_spec: TruckSpec,
        drone_spec: DroneSpec,
        n_drone_trucks: int = 1,
        n_supply_trucks: int = 1,
    ):
        self.nodes: Dict[int, Node] = {n.node_id: n for n in nodes}
        self.depot = self._get_unique("DEPOT")
        self.hubs = self._get_all("HUB")
        self.demands = [n for n in nodes if n.is_demand()]

        self.drone_truck_spec = drone_truck_spec
        self.supply_truck_spec = supply_truck_spec
        self.drone_spec = drone_spec
        self.n_drone_trucks = n_drone_trucks
        self.n_supply_trucks = n_supply_trucks

        self.truck_accessible = [self.depot] + self.hubs + [d for d in self.demands if d.mode == "TRUCK"]
        self.anchor_of: Dict[int, int] = {}
        self._precompute_anchors()

    def _get_unique(self, ntype: str) -> Node:
        cand = [n for n in self.nodes.values() if n.node_type.upper() == ntype.upper()]
        if len(cand) != 1:
            raise ValueError(f"{ntype} 节点数量应为 1，当前={len(cand)}")
        return cand[0]

    def _get_all(self, ntype: str) -> List[Node]:
        return [n for n in self.nodes.values() if n.node_type.upper() == ntype.upper()]

    def _precompute_anchors(self) -> None:
        for d in self.demands:
            if d.mode == "TRUCK":
                self.anchor_of[d.node_id] = d.node_id
                continue

            req = 1 if d.mode == "DRONE1" else 2
            best: Optional[Tuple[float, int]] = None
            for a in self.truck_accessible:
                feasible, _, _, _ = drone_mission_eval(a, d, req, self.drone_spec, extra_service_min=d.service_min)
                if not feasible:
                    continue
                one_way_km = haversine_km(a.lat, a.lon, d.lat, d.lon)
                if best is None or one_way_km < best[0]:
                    best = (one_way_km, a.node_id)
            self.anchor_of[d.node_id] = self.depot.node_id if best is None else best[1]

    def _travel_km(self, u_id: int, v_id: int) -> float:
        u, v = self.nodes[u_id], self.nodes[v_id]
        return haversine_km(u.lat, u.lon, v.lat, v.lon)

    def _truck_travel_time_min(self, km: float, truck: TruckSpec) -> float:
        return (km / max(1e-9, truck.speed_kmh)) * 60.0

    def build(self) -> Tuple[List[TruckRoute], List[TruckRoute], List[int]]:
        infeasible: List[int] = []
        supply_routes = self._build_supply_routes()
        drone_routes = self._build_drone_truck_routes(infeasible)
        return supply_routes, drone_routes, infeasible

    def _build_supply_routes(self) -> List[TruckRoute]:
        if not self.hubs or self.n_supply_trucks <= 0:
            return []

        total_demand = sum(d.demand_kg for d in self.demands)
        hub = min(self.hubs, key=lambda h: self._travel_km(self.depot.node_id, h.node_id))

        remaining = total_demand
        routes: List[TruckRoute] = []

        for t in range(self.n_supply_trucks):
            if remaining <= 1e-9:
                break

            cap = self.supply_truck_spec.capacity_kg
            deliver = min(cap, remaining)
            one_way_km = self._travel_km(self.depot.node_id, hub.node_id)
            km = 2.0 * one_way_km
            time_min = 2.0 * self._truck_travel_time_min(one_way_km, self.supply_truck_spec)

            routes.append(
                TruckRoute(
                    truck_name=f"SupplyTruck_{t+1}",
                    stops=[self.depot.node_id, hub.node_id, self.depot.node_id],
                    missions=[],
                    total_travel_km=km,
                    total_time_min=time_min,
                    delivered_kg=deliver,
                )
            )
            remaining -= deliver

        if remaining > 1e-9 and routes:
            last = routes[-1]
            hub_id = last.stops[1]
            one_way_km = self._travel_km(self.depot.node_id, hub_id)
            trip_km = 2.0 * one_way_km
            trip_time = 2.0 * self._truck_travel_time_min(one_way_km, self.supply_truck_spec)
            while remaining > 1e-9:
                deliver = min(self.supply_truck_spec.capacity_kg, remaining)
                last.stops.extend([hub_id, self.depot.node_id])
                last.total_travel_km += trip_km
                last.total_time_min += trip_time
                last.delivered_kg += deliver
                remaining -= deliver

        return routes

    def _build_drone_truck_routes(self, infeasible: List[int]) -> List[TruckRoute]:
        unserved = {d.node_id for d in self.demands}
        routes: List[TruckRoute] = []

        for d in self.demands:
            if d.mode in ("DRONE1", "DRONE2"):
                a_id = self.anchor_of[d.node_id]
                a = self.nodes[a_id]
                req = 1 if d.mode == "DRONE1" else 2
                ok, _, _, _ = drone_mission_eval(a, d, req, self.drone_spec, extra_service_min=d.service_min)
                if not ok:
                    infeasible.append(d.node_id)

        hubs = self.hubs[:] if self.hubs else [self.depot]

        for t in range(self.n_drone_trucks):
            if not unserved:
                break

            cap = self.drone_truck_spec.capacity_kg
            load_left = cap
            cur_stop = self.depot.node_id
            cur_time = 0.0
            cur_km = 0.0

            stops = [cur_stop]
            missions: List[DroneMission] = []
            delivered = 0.0

            stall_guard = 0
            while unserved:
                candidates = []
                for did in list(unserved):
                    d = self.nodes[did]
                    if d.demand_kg > load_left + 1e-9:
                        continue

                    anchor_id = self.anchor_of[did]
                    anchor = self.nodes[anchor_id]
                    move_km = self._travel_km(cur_stop, anchor_id)
                    move_t = self._truck_travel_time_min(move_km, self.drone_truck_spec)

                    if d.mode == "TRUCK":
                        extra_t = max(0.0, d.service_min)
                        mission = None
                    else:
                        req = 1 if d.mode == "DRONE1" else 2
                        feasible, rt_km, ft_min, e_wh = drone_mission_eval(anchor, d, req, self.drone_spec, extra_service_min=d.service_min)
                        if not feasible:
                            continue
                        extra_t = ft_min
                        payload_each = d.demand_kg if req == 1 else d.demand_kg / 2.0
                        mission = DroneMission(did, anchor_id, req, payload_each, rt_km, ft_min, e_wh)

                    score = (move_t + extra_t) / max(1e-9, d.weight)
                    candidates.append((score, move_km, move_t, extra_t, did, anchor_id, mission))

                if not candidates:
                    refill_id = min(hubs, key=lambda h: self._travel_km(cur_stop, h.node_id)).node_id
                    moved = False
                    if refill_id != cur_stop:
                        km = self._travel_km(cur_stop, refill_id)
                        cur_km += km
                        cur_time += self._truck_travel_time_min(km, self.drone_truck_spec)
                        cur_stop = refill_id
                        stops.append(cur_stop)
                        moved = True
                    if load_left >= cap - 1e-9 and not moved:
                        infeasible.extend(list(unserved))
                        break
                    load_left = cap
                    stall_guard += 1
                    if stall_guard > len(self.demands) + 5:
                        infeasible.extend(list(unserved))
                        break
                    continue

                stall_guard = 0
                candidates.sort(key=lambda x: x[0])
                _, move_km, move_t, extra_t, did, anchor_id, mission = candidates[0]
                d = self.nodes[did]

                if anchor_id != cur_stop:
                    cur_km += move_km
                    cur_time += move_t
                    cur_stop = anchor_id
                    stops.append(cur_stop)

                cur_time += extra_t
                if mission is not None:
                    missions.append(mission)

                load_left -= d.demand_kg
                delivered += d.demand_kg
                unserved.remove(did)

                same_anchor = [x for x in list(unserved) if self.anchor_of[x] == cur_stop and self.nodes[x].demand_kg <= load_left + 1e-9]
                same_anchor.sort(key=lambda x: self.nodes[x].weight, reverse=True)
                for sid in same_anchor:
                    s = self.nodes[sid]
                    if s.mode == "TRUCK":
                        cur_time += max(0.0, s.service_min)
                    else:
                        req = 1 if s.mode == "DRONE1" else 2
                        anchor = self.nodes[cur_stop]
                        feasible, rt_km, ft_min, e_wh = drone_mission_eval(anchor, s, req, self.drone_spec, extra_service_min=s.service_min)
                        if not feasible:
                            continue
                        payload_each = s.demand_kg if req == 1 else s.demand_kg / 2.0
                        missions.append(DroneMission(sid, cur_stop, req, payload_each, rt_km, ft_min, e_wh))
                        cur_time += ft_min
                    load_left -= s.demand_kg
                    delivered += s.demand_kg
                    unserved.remove(sid)

            if cur_stop != self.depot.node_id:
                back_km = self._travel_km(cur_stop, self.depot.node_id)
                cur_km += back_km
                cur_time += self._truck_travel_time_min(back_km, self.drone_truck_spec)
                stops.append(self.depot.node_id)

            routes.append(
                TruckRoute(
                    truck_name=f"DroneTruck_{t+1}",
                    stops=stops,
                    missions=missions,
                    total_travel_km=cur_km,
                    total_time_min=cur_time,
                    delivered_kg=delivered,
                )
            )

        if unserved:
            infeasible.extend(list(unserved))

        return routes


# =========================
# 6) 输出 + 可视化
# =========================
def print_solution(nodes: Dict[int, Node], supply_routes: List[TruckRoute], drone_routes: List[TruckRoute], infeasible: List[int]) -> None:
    def nname(nid: int) -> str:
        n = nodes[nid]
        return f"{n.node_type}:{nid}"

    if infeasible:
        print("\n[WARN] 下列受灾点在当前参数/容量/锚点下不可行或未分配：")
        print("  " + ", ".join(str(i) for i in sorted(set(infeasible))))

    if supply_routes:
        print("\n===== 普通卡车（补给 Hub）初始方案 =====")
        for r in supply_routes:
            print(f"\n{r.truck_name}: delivered={r.delivered_kg:.1f}kg, travel={r.total_travel_km:.2f}km, time={r.total_time_min:.1f}min")
            print("  Stops:", " -> ".join(nname(x) for x in r.stops))

    print("\n===== 载机卡车（2 无人机）初始方案 =====")
    for r in drone_routes:
        print(f"\n{r.truck_name}: delivered={r.delivered_kg:.1f}kg, travel={r.total_travel_km:.2f}km, time={r.total_time_min:.1f}min")
        print("  Stops:", " -> ".join(nname(x) for x in r.stops))
        if r.missions:
            print("  Drone missions:")
            for m in r.missions:
                d = nodes[m.demand_node_id]
                a = nodes[m.anchor_node_id]
                print(
                    f"    - demand {d.node_id}({d.mode}, w={d.weight}, q={d.demand_kg}kg) "
                    f"from anchor {a.node_id}: drones={m.required_drones}, payload_each={m.payload_each_kg:.1f}kg, "
                    f"rt={m.roundtrip_km:.2f}km, t={m.flight_time_min:.1f}min, E_each={m.energy_each_wh:.0f}Wh"
                )


def plot_solution(nodes: Dict[int, Node], supply_routes: List[TruckRoute], drone_routes: List[TruckRoute]) -> None:
    plt.figure()

    for n in nodes.values():
        if n.is_depot():
            plt.plot(n.lon, n.lat, "ks", markersize=10)
            plt.text(n.lon, n.lat, f" DEPOT({n.node_id})")
        elif n.is_hub():
            plt.plot(n.lon, n.lat, "g^", markersize=8)
            plt.text(n.lon, n.lat, f" HUB({n.node_id})")
        else:
            if n.mode == "TRUCK":
                plt.plot(n.lon, n.lat, "bo", markersize=5)
            elif n.mode == "DRONE1":
                plt.plot(n.lon, n.lat, "co", markersize=5)
            else:
                plt.plot(n.lon, n.lat, "mo", markersize=5)
            plt.text(n.lon, n.lat, f" D{n.node_id}")

    def draw_route(r: TruckRoute, style: str, label: str):
        xs, ys = [], []
        for nid in r.stops:
            nn = nodes[nid]
            xs.append(nn.lon)
            ys.append(nn.lat)
        plt.plot(xs, ys, style, label=label)

    for r in supply_routes:
        draw_route(r, "--", f"{r.truck_name}")

    for r in drone_routes:
        draw_route(r, "-o", f"{r.truck_name}")
        for m in r.missions:
            a = nodes[m.anchor_node_id]
            d = nodes[m.demand_node_id]
            plt.plot([a.lon, d.lon], [a.lat, d.lat], "r:")
            plt.plot([d.lon, a.lon], [d.lat, a.lat], "r:")

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Initial Solution (Nearest Neighbor) - Truck + 2 Drones")
    plt.legend()
    plt.show()


# =========================
# 7) main
# =========================
def main() -> None:
    input_path = "customerData.xlsx"  # 或 .csv

    drone_truck = TruckSpec(name="DroneTruck", capacity_kg=300.0, speed_kmh=40.0)
    supply_truck = TruckSpec(name="SupplyTruck", capacity_kg=2000.0, speed_kmh=50.0)

    drone = DroneSpec(
        name="DJI_FC100",
        max_payload_kg=30.0,
        cruise_speed_kmh=60.0,
        battery_wh=3000.0,
        usable_battery_frac=0.90,
        base_power_w=1500.0,
        power_per_kg_w=25.0,
    )

    n_drone_trucks = 1
    n_supply_trucks = 1

    nodes = load_nodes(input_path)
    builder = InitialSolutionBuilder(
        nodes=nodes,
        drone_truck_spec=drone_truck,
        supply_truck_spec=supply_truck,
        drone_spec=drone,
        n_drone_trucks=n_drone_trucks,
        n_supply_trucks=n_supply_trucks,
    )

    supply_routes, drone_routes, infeasible = builder.build()
    print_solution(builder.nodes, supply_routes, drone_routes, infeasible)
    plot_solution(builder.nodes, supply_routes, drone_routes)


if __name__ == "__main__":
    main()
