"""``torch.backends``: the questions people ask before picking a device."""


class mps:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def is_built() -> bool:
        return False


class cudnn:
    deterministic = False
    benchmark = False
