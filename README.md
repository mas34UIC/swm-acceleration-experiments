This is an exact copy of the SWM version and modified files I've been using 
to perform experiments.

I think you should be able to install it using the following commands:

```bash
git clone https://github.com/mas34UIC/swm-acceleration-experiments.git
cd stable-worldmodel
uv venv --python=3.10 && source .venv/bin/activate
uv sync --extra all --group dev
```

Please tell me if the build doesn't work.

My implementations are messy as I've been moving quickly trying to determine what directions are promising.
Modify and scrutinize as much as you would like.

Furthermore, ask questions when you are confused by how something has been implemented, and I can help you debug and make it better.
For example, the quantization code is not documented and confusing.
I will write some documentation for everything as you guys need it.

Pretrained models and dataset used can be found here: https://huggingface.co/mas34.

Refer to the origional SWM repo for its readme: https://github.com/galilai-group/stable-worldmodel.