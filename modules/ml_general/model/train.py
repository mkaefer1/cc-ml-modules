"""Train the module's network (CPU is fine for a model this small).

    uv run python modules/ml_general/model/train.py      -> out/ml_general/model.pt
"""

import numpy as np
import torch

from cc_ml_modules.paths import module_of_script, out_dir
from dataset import make_dataset
from network import CcMlp

OUT = out_dir(module_of_script(__file__))
torch.manual_seed(0)
x_train_np, y_train_np = make_dataset(200_000, seed=0)
x_test, y_test = make_dataset(20_000, seed=1)
x_train: torch.Tensor = torch.from_numpy(x_train_np)
y_train: torch.Tensor = torch.from_numpy(y_train_np)

model = CcMlp()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_train, y_train), batch_size=512, shuffle=True
)

for epoch in range(60):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(xb), yb)
        loss.backward()
        opt.step()
    sched.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x_test)).numpy()
    print(
        f"epoch {epoch:2d}  test MAE {np.abs(pred - y_test).mean():.4f} (fraction of line rate)"
    )

torch.save(model.state_dict(), OUT / "model.pt")
np.save(OUT / "x_test.npy", x_test)
print(f"saved {OUT / 'model.pt'}")
