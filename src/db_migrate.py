"""启动期数据库迁移。

应用自己跑 ``alembic upgrade head``，而不是依赖部署脚本里的一句手工命令：
迁移与代码是同一个版本单元，漏跑一次就会让新代码撞上旧表，而报错往往
发生在业务路径深处，很难一眼看出是"忘了迁移"。

失败时抛异常、拒绝启动——带着不匹配的 schema 提供服务，比启动失败更糟。
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def upgrade_to_head() -> None:
    from alembic import command
    from alembic.config import Config as AlembicConfig

    root = Path(__file__).resolve().parents[1]
    cfg = AlembicConfig(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    logger.info("[migrate] upgrading database to head")
    command.upgrade(cfg, "head")
    logger.info("[migrate] database is at head")


def stamp_head() -> None:
    """把 alembic 版本戳直接置到 head（不执行迁移）。

    供 init_db() 的 ORM 建表路径收尾：表已存在时启动迁移应识别为已就绪，
    而不是重跑 initial schema 撞表挂起。
    """
    from alembic import command
    from alembic.config import Config as AlembicConfig

    root = Path(__file__).resolve().parents[1]
    cfg = AlembicConfig(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    command.stamp(cfg, "head")
    logger.info("[migrate] stamped database to head (ORM create_all path)")


__all__ = ["upgrade_to_head", "stamp_head"]
