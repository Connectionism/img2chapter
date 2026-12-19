"""通用插件注册表：OCR 引擎、分段器、标题抽取器、导出器共用。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


@dataclass
class Entry(Generic[T]):
    name: str
    cls: type
    aliases: tuple[str, ...] = ()
    description: str = ""
    requires: tuple[str, ...] = ()
    order: int = 100
    # True = 装好依赖即可在无网环境运行（模型随包或不需模型）
    offline: bool = True
    meta: dict[str, Any] = field(default_factory=dict)


class RegistryError(KeyError):
    pass


class Registry(Generic[T]):
    """按名字注册实现类，支持别名、排序、依赖声明。

    新增一种实现只需：

        @SEGMENTERS.register("my_rule", description="自定义分段")
        class MySegmenter(Segmenter):
            ...
    """

    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, Entry[T]] = {}
        self._aliases: dict[str, str] = {}

    # ---------- 注册 ----------
    def register(
        self,
        name: str,
        *,
        aliases: tuple[str, ...] = (),
        description: str = "",
        requires: tuple[str, ...] = (),
        order: int = 100,
        offline: bool = True,
        meta: dict[str, Any] | None = None,
    ) -> Callable[[type], type]:
        def deco(cls: type) -> type:
            self.add(cls, name=name, aliases=aliases, description=description,
                     requires=requires, order=order, offline=offline, meta=meta)
            return cls

        return deco

    def add(
        self,
        cls: type,
        *,
        name: str | None = None,
        aliases: tuple[str, ...] = (),
        description: str = "",
        requires: tuple[str, ...] = (),
        order: int = 100,
        offline: bool = True,
        meta: dict[str, Any] | None = None,
    ) -> None:
        key = name or getattr(cls, "name", None) or cls.__name__.lower()
        if key in self._entries:
            raise RegistryError(f"{self.kind} 注册表中已存在名称: {key}")
        entry = Entry(name=key, cls=cls, aliases=tuple(aliases), description=description,
                      requires=tuple(requires), order=order, offline=bool(offline),
                      meta=dict(meta or {}))
        self._entries[key] = entry
        for alias in aliases:
            if alias in self._aliases or alias in self._entries:
                raise RegistryError(f"{self.kind} 注册表中别名冲突: {alias}")
            self._aliases[alias] = key

    # ---------- 查询 ----------
    def resolve(self, name: str | None) -> str | None:
        if name is None:
            return None
        key = str(name).strip()
        if key in self._entries:
            return key
        low = key.lower()
        if low in self._entries:
            return low
        if low in self._aliases:
            return self._aliases[low]
        return None

    def has(self, name: str | None) -> bool:
        return self.resolve(name) is not None

    def entry(self, name: str) -> Entry[T]:
        key = self.resolve(name)
        if key is None:
            options = "、".join(e.name for e in self.available())
            raise RegistryError(f"未知{self.kind}: {name!r}；可选: {options or '（无）'}")
        return self._entries[key]

    def create(self, name: str, **options: Any) -> T:
        return self.entry(name).cls(**options)  # type: ignore[call-arg]

    def available(self) -> list[Entry[T]]:
        return sorted(self._entries.values(), key=lambda e: (e.order, e.name))

    def names(self) -> list[str]:
        return [e.name for e in self.available()]

    def __iter__(self) -> Iterator[Entry[T]]:
        return iter(self.available())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.resolve(name) is not None


def missing_modules(requires: tuple[str, ...] | list[str]) -> list[str]:
    """返回未安装的模块名；requires 为空表示无第三方依赖。"""
    import importlib.util

    missing = []
    for mod in requires:
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        except (ImportError, ValueError):
            missing.append(mod)
    return missing
