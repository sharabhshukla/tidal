"""Request and response models. The instance and schedule formats are the solver's JSON formats
(see mirp_alns/README.md); they are typed here so the OpenAPI docs show them."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---- instance -------------------------------------------------------------------
class Tank(BaseModel):
    product: str
    tank_min: float = Field(ge=0, description="kt")
    tank_max: float = Field(ge=0, description="kt")
    initial: float = Field(ge=0, description="kt at the start of period 1")
    rate_min: float = Field(ge=0, description="production (producer) or consumption (consumer), kt per period")
    rate_max: float = Field(ge=0)
    price: float = Field(description="$ per kt: paid at producers, earned at consumers")


class Port(BaseModel):
    name: str
    kind: Literal["producer", "consumer"]
    x: float = Field(description="nm")
    y: float = Field(description="nm")
    tanks: list[Tank] = Field(min_length=1)
    port_fee: float = Field(ge=0)
    min_stay: int = Field(ge=1)
    max_stay: int = Field(ge=1)


class Ship(BaseModel):
    name: str
    capacity: float = Field(gt=0, description="kt, shared by all products")
    speed_kn: float = Field(gt=0)
    cost_per_nm: float = Field(ge=0)
    charter_per_day: float = Field(ge=0, description="charged for the whole horizon if the ship is used")
    handling_per_period: float = Field(gt=0, description="kt loaded or discharged per period")
    operating_cost: float = Field(ge=0, description="per period with cargo handled")
    start_port: str
    start_period: int = Field(ge=1)
    initial_load: dict[str, float] = Field(default_factory=dict)


class Instance(BaseModel):
    model_config = ConfigDict(extra="allow")  # e.g. "generator" metadata is kept and ignored
    name: str
    horizon: int = Field(ge=1, description="periods (days)")
    products: list[str] = Field(min_length=1)
    ports: list[Port] = Field(min_length=2)
    ships: list[Ship] = Field(min_length=1)


# ---- schedule -------------------------------------------------------------------
class Operation(BaseModel):
    period: int
    product: str
    quantity: float


class Call(BaseModel):
    port: str
    arrival: int
    departure: int
    operations: list[Operation] = Field(default_factory=list)


class ShipSchedule(BaseModel):
    ship: str
    calls: list[Call]


class Schedule(BaseModel):
    model_config = ConfigDict(extra="allow")
    instance: str
    ships: list[ShipSchedule]
    port_rates: dict[str, dict[str, list[float]]] = Field(
        description="port -> product -> production/consumption per period (horizon values)")


# ---- jobs -----------------------------------------------------------------------
class SolveRequest(BaseModel):
    instance: Instance
    time_limit: float | None = Field(None, description="seconds; default and bounds come from the server settings")
    seed: int = 0
    threads: int | None = Field(None, ge=1, le=256, description="CPU threads for cuOpt")
    initial_schedule: Schedule | None = Field(
        None, description="warm start, e.g. the previous plan: its routes are the starting point")


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class Verification(BaseModel):
    feasible: bool
    profit: float | None = None
    errors: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class Job(BaseModel):
    id: str
    status: JobStatus
    instance_name: str
    time_limit: float
    seed: int
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    queue_position: int | None = Field(None, description="0 = next to start (queued jobs only)")
    elapsed: float | None = Field(None, description="seconds since the solve started")
    best_profit: float | None = Field(None, description="best verified-format profit found so far")
    progress: list[tuple[float, float]] = Field(
        default_factory=list, description="[seconds, profit] at each new best")
    error: str | None = None


class JobResult(BaseModel):
    job: Job
    profit: float
    schedule: Schedule
    verification: Verification


class VerifyRequest(BaseModel):
    instance: Instance
    schedule: Schedule


class Health(BaseModel):
    status: Literal["ok"]
    queued: int
    running: int
    max_concurrent: int
    time_limit: dict[str, float]
