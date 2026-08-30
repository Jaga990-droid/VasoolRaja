"""Typed delivery facts derived only from cited document extraction."""
from __future__ import annotations

from pydantic import BaseModel, Field


class DeliveryFinding(BaseModel):
    case_id: str
    status: str
    expected_delivery_date: str | None = None
    actual_delivery_date: str | None = None
    delay_days: int | None = None
    quantity_ordered: str | None = None
    quantity_delivered: str | None = None
    quantity_accepted: str | None = None
    damaged_quantity: str | None = None
    acceptance_status: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    requires_review: bool = False
    semantic_summary: str | None = None
    reasoning_provider: str = "deterministic_delivery_facts"
    agent_version: str = "delivery-intelligence-v1"
