import torch, torch.distributed as dist, os, datetime
from exllamav3.model.model_tp_shared import SMProducer, SMConsumer
from exllamav3.model.model_tp_backend import TPBackend
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.mlp import GatedMLP


class Wire(TPBackend):
    calls = 0

    def all_reduce(self, tensor, contribution=True):
        if not contribution:
            tensor.zero_()
        self.calls += 1
        dist.all_reduce(tensor)

    def broadcast(self, tensor, src_device):
        dist.broadcast(tensor, src_device)

    def end_cpu_reduce_jobs(self):
        pass


def install(model, rank):
    torch.cuda.set_device(0)
    dist.init_process_group(
        "nccl",
        init_method="tcp://" + os.environ["HEAD_IP"] + ":29649",
        world_size=2,
        rank=rank,
        timeout=datetime.timedelta(seconds=600),
    )
    wire = Wire()
    producer = SMProducer(buffer_size=64 * 1024**2)
    consumer = SMConsumer(producer, device=0)
    ctx = dict(
        consumer=consumer,
        device=0,
        output_device=0,
        active_devices=[0, 1],
        backend=wire,
    )

    def hook(m):
        orig = m.load

        def load(device, **kw):
            plan = [{}, {}]
            for a in m.make_tp_allocation({"moe_tensor_split": True}):
                assert a.channels_to_split % 2 == 0, (a.key, vars(a))
                half = a.channels_to_split // 2 * (a.channel_width or 1)
                for r in range(2):
                    plan[r][a.key] = (r * half, (r + 1) * half, a.channel_unit)
            ctx["plan"] = plan
            with model.config.stc.eager_load():
                model.config.loading_for_tp = True
                try:
                    orig(torch.device("cpu"))
                finally:
                    model.config.loading_for_tp = False
                ex = m.tp_export(plan, producer)
                shard = m.tp_import(ctx, ex, plan[rank])
                torch.cuda.synchronize()
                producer.clear()
            print("TP", rank, plan[rank], flush=True)
            m.__dict__ = shard.__dict__

        m.load = load

    for b in model.modules:
        if isinstance(getattr(b, "mlp", None), (GatedMLP, BlockSparseMLP)):
            hook(b.mlp)
    old = model.prepare_inputs

    def prepare(ids, params):
        params["backend"] = wire
        return old(ids, params)

    model.prepare_inputs = prepare
    wire.release = lambda: (consumer.close(), producer.close())
    return wire
