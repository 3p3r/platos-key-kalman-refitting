"""Independent PEFT loader check on the ten fit questions. No extraction or answer file."""
from .engine import Engine
from .late_common import Job, check, load, sha
from .late_eval import greedy, save


def main():
    import peft
    job = Job("peft")
    f = job.folder
    job.info["peft"] = peft.__version__
    e = Engine("S")
    adapter = f/"edit"
    digest = sha(adapter/"adapter_model.safetensors")
    check(digest==load(f/"solver.json")["edit"]["sha"],"Corrupt adapter")
    e.model = peft.PeftModel.from_pretrained(e.model, str(adapter.resolve()),
                                            is_trainable=False,local_files_only=True).eval()
    layers = [k for k,v in e.model.named_modules() if hasattr(v,"lora_A")]
    check(layers==["base_model.model.model.layers.23.mlp.down_proj"],"PEFT attached to wrong layer")
    check(not any(v.requires_grad for v in e.model.parameters()),"Model is trainable")
    lines = []
    for i, row in enumerate(load(f/"prompts.json")["edit"]):
        line = greedy(e,row["1"])
        lines.append(line)
        print(i,line["line"])
        save(f/"peft.json",dict(version=peft.__version__,layers=layers,sha=digest,lines=lines))
        job.update(e,group=i)
    job.update(e,"done")


if __name__=="__main__":
    main()
