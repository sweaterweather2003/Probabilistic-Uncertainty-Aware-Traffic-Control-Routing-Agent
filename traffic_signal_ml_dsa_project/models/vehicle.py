from dataclasses import dataclass, field


@dataclass
class Vehicle:
    vehicle_id: int
    direction: str
    emergency: bool = False
    arrival_step: int = 0
    wait_time: int = 0
    completed: bool = False
    destination: str | None = None
    route: tuple = ()
    initial_route: tuple = ()
    traveled_nodes: list[str] = field(default_factory=list)
    route_index: int = 0
    edge_entry_step: int = 0
    detour_history: list[tuple[str, ...]] = field(default_factory=list)
    origin: str | None = None
    turning_back: bool = False
    turnaround_start_step: int = 0
    turnaround_start_progress: float = 0.0
    turnaround_duration_steps: int = 0

    def __post_init__(self):
        self.route = tuple(self.route)
        self.initial_route = tuple(self.initial_route or self.route)
        if not self.traveled_nodes:
            start = self.origin or (
                self.initial_route[0] if self.initial_route else None
            )
            if start is not None:
                self.traveled_nodes.append(start)
