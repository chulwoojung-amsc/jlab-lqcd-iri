# BNL deployment: stubbed. The original pulled cluster events / storage usage from
# JLab's lqcd web portal (lqcd.jlab.org), which has no BNL equivalent. These
# return empty so the status/events API works without an external portal. Wire up
# a real BNL status/usage source here if/when one exists.
import json
from pydantic import BaseModel, Field
from ..apilogger import get_stream_logger
from ..config import LOG_LEVEL

logger = get_stream_logger(__name__, LOG_LEVEL)


class BNLLqcdEvent(BaseModel):
    id: int = Field(description="Event ID", default=0)
    subject: str = Field(description="Event subject", default="N/A")
    content: str = Field(description="Event content", default="N/A")
    ctime: int = Field(description="Event creation time in seconds since epoch", default=0)
    display: bool = Field(description="Whether to display the event", default=False)

    def to_json(self):
        return self.model_dump_json()

    @staticmethod
    def from_json(json_str: str | dict):
        if isinstance(json_str, dict):
            return BNLLqcdEvent(**json_str)
        return BNLLqcdEvent(**json.loads(json_str))


async def get_lqcd_cluster_events() -> list[BNLLqcdEvent]:
    return []


async def get_total_cache_size() -> int:
    return 0


async def get_total_work_disk_size() -> float:
    return 0.0


async def get_total_volatile_disk_size() -> int:
    return 0
