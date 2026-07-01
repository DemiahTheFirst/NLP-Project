"""Pydantic schemas validating the LLM output."""

from typing import Literal

from pydantic import BaseModel, Field

Level = Literal["Low", "Medium", "High"]


class Company(BaseModel):
    name: str
    ticker: str


class Collection(BaseModel):
    newsapi_query: str
    bluesky_queries: list[str]


class PlanQueries(BaseModel):
    opportunity: list[str]
    risk: list[str]
    trend: list[str]


class Plan(BaseModel):
    sources: list[Literal["newsapi", "finnhub", "yfinance", "bluesky"]] = Field(min_length=1)
    companies: list[Company] = Field(min_length=1)
    collection: Collection
    queries: PlanQueries


class Opportunity(BaseModel):
    title: str
    description: str
    impact_level: Level
    evidence: list[int] = Field(min_length=1)


class Risk(BaseModel):
    title: str
    description: str
    category: Literal["competitive", "regulatory", "sentiment", "supply_chain"]
    severity_level: Level
    evidence: list[int] = Field(min_length=1)


class Trend(BaseModel):
    title: str
    description: str
    category: Literal["technology", "customer_behaviour", "industry"]
    evidence: list[int] = Field(min_length=1)


class Recommendation(BaseModel):
    recommendation: str
    expected_impact: str
    priority: Level
    expected_risk_level: Level
    risk_category: Literal["financial", "operational", "strategic"]
    evidence: list[int] = Field(min_length=1)


class Briefing(BaseModel):
    what_happened: str
    why_it_matters: str
    what_next: str


class Sufficiency(BaseModel):
    sufficient: bool
    reason: str
    gaps: list[str]


class Verdict(BaseModel):
    verdict: Literal["pass", "fail"]
    reason: str