"""Count requested axes only at decisions and actual green exposure on every tick."""
from environment.local_control import reference_axis
from evaluation.baselines import decode


class ActionCounts:
    def __init__(self):
        self.joint = [0] * 16
        self.hold = [0] * 4
        self.ns_green = [0] * 4
        self.ew_green = [0] * 4

    def decision(self, net, action):
        self.joint[action] += 1
        for i, axis in enumerate(decode(action)):
            self.hold[i] += int(axis == reference_axis(net.lights[i]))

    def tick(self, net):
        for i, light in enumerate(net.lights):
            self.ns_green[i] += int(light.state == "GREEN_NS")
            self.ew_green[i] += int(light.state == "GREEN_EW")

    def fields(self):
        values = {"decisions": sum(self.joint)}
        values.update({"request_%02d" % i: n for i, n in enumerate(self.joint)})
        for i in range(4):
            prefix = "i%d_" % (i + 1)
            values[prefix + "hold"] = self.hold[i]
            values[prefix + "ns_green"] = self.ns_green[i]
            values[prefix + "ew_green"] = self.ew_green[i]
        return values


def distribution(rows):
    counts = [sum(r["request_%02d" % i] for r in rows) for i in range(16)]
    total = sum(counts)
    ticks = sum(r["steps"] for r in rows)
    lights = []
    for i in range(4):
        prefix = "i%d_" % (i + 1)
        ns = sum(n for action, n in enumerate(counts) if not (action & (1 << i)))
        lights.append(dict(ns=ns, hold=sum(r[prefix + "hold"] for r in rows),
                           green_ns=sum(r[prefix + "ns_green"] for r in rows),
                           green_ew=sum(r[prefix + "ew_green"] for r in rows)))
    return dict(total=total, ticks=ticks, counts=counts, lights=lights,
                switches=sum(r["phase_changes"] for r in rows), runs=len(rows))


def empty_fields():
    return dict.fromkeys(ActionCounts().fields(), "")
