from abc import ABC, abstractmethod
from dataclasses import dataclass
import robotic as ry

class Movement(ABC):
    def __init__(
        self,
        C: ry.Config,
        bot: ry.BotOp,
        **kwargs
    ):
        self.C = C
        self.bot = bot
        self.parameters: dataclass = None

    def set_parameters(self, **kwargs):
        for (name, val) in kwargs.items():
            self.parameters.__setattr__(name, val)

    @abstractmethod
    def solve(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def move(self) -> None:
        raise NotImplementedError
