"""
Підрахунок ресурсів мережі без її створення: параметри, MACs, пам'ять.
Формули відповідають шарам з model.py (перевіряється в check_setup.py).
"""
from .search_space import Architecture


def se_hidden(channels: int) -> int:
    """Розмір прихованого шару SE-блоку."""
    return max(4, channels // 4)


class ResourceCounter:
    def __init__(self):
        self.params = 0
        self.macs = 0
        self.peak_act = 0   # макс. к-сть чисел в активаціях одночасно
        self.layers = 0

    def conv(self, cin, cout, k, stride, h, groups=1, extra=0):
        """Згортка + BatchNorm. Повертає розмір виходу."""
        h_out = (h + 2 * (k // 2) - k) // stride + 1
        self.params += k * k * (cin // groups) * cout + 2 * cout     # ваги + gamma/beta BatchNorm
        self.macs += k * k * (cin // groups) * cout * h_out * h_out
        self.peak_act = max(self.peak_act, cin * h * h + cout * h_out * h_out + extra)
        self.layers += 1
        return h_out

    def se(self, c, h, extra=0):
        r = se_hidden(c)
        self.params += c * r + r + r * c + c
        self.macs += 2 * c * r
        self.peak_act = max(self.peak_act, 2 * c * h * h + extra)
        self.layers += 2


def count_resources(arch: Architecture) -> dict:
    cnt = ResourceCounter()
    h = cnt.conv(arch.in_channels, arch.stem_channels, 3, 2, arch.input_size)
    cin = arch.stem_channels
    n_blocks = 0
    for i, st in enumerate(arch.stages):
        for b in range(st.n_blocks):
            stride = 2 if (i > 0 and b == 0) else 1
            cout = st.channels
            # для skip-з'єднання вхід блоку треба тримати в пам'яті
            extra = cin * h * h if (stride == 1 and cin == cout) else 0
            if st.block == "conv":
                h2 = cnt.conv(cin, cout, st.kernel, stride, h, extra=extra)
                if st.se:
                    cnt.se(cout, h2, extra)
            elif st.block == "dsconv":
                h2 = cnt.conv(cin, cin, st.kernel, stride, h, groups=cin, extra=extra)
                cnt.conv(cin, cout, 1, 1, h2, extra=extra)
                if st.se:
                    cnt.se(cout, h2, extra)
            else:  # mbconv
                hidden = cin * st.expansion
                if st.expansion != 1:
                    cnt.conv(cin, hidden, 1, 1, h, extra=extra)
                h2 = cnt.conv(hidden, hidden, st.kernel, stride, h, groups=hidden, extra=extra)
                if st.se:
                    cnt.se(hidden, h2, extra)
                cnt.conv(hidden, cout, 1, 1, h2, extra=extra)
            h, cin = h2, cout
            n_blocks += 1
    # класифікаційна голова: GAP + Linear
    cnt.params += cin * arch.num_classes + arch.num_classes
    cnt.macs += cin * arch.num_classes
    cnt.layers += 1

    return {
        "params": int(cnt.params),
        "macs": int(cnt.macs),
        "mflops": round(2 * cnt.macs / 1e6, 4),
        "peak_act_kb": round(cnt.peak_act * 4 / 1024, 2),   # float32 = 4 байти
        "model_kb": round(cnt.params * 4 / 1024, 2),
        "model_kb_int8": round(cnt.params / 1024, 2),
        "n_blocks": n_blocks,
        "n_layers": cnt.layers,
    }


def check_constraints(res: dict, constraints: dict) -> tuple[bool, float]:
    """Чи вкладається мережа в обмеження, напр. {'params': 500_000, 'macs': 50e6}.
    Повертає (так/ні, сумарне відносне перевищення)."""
    violation = 0.0
    for name, limit in (constraints or {}).items():
        if limit and res[name] > limit:
            violation += (res[name] - limit) / limit
    return violation == 0.0, violation
