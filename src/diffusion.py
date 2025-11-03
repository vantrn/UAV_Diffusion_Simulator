import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

def cosine_beta_schedule(T, s=0.008):
    x = torch.linspace(0, T, T+1)
    alphas_cumprod = torch.cos(((x/T)+s)/(1+s)*np.pi/2)**2
    alphas_cumprod = alphas_cumprod/alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:]/alphas_cumprod[:-1])
    return betas.clamp(1e-5, 0.02)

class MLP(nn.Module):
    def __init__(self, dim_in, dim_cond, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in+dim_cond+1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim_in)
        )
    def forward(self, x_noisy, t, cond):
        t = t.float().unsqueeze(-1)/100.0
        return self.net(torch.cat([x_noisy, cond, t], dim=-1))

class ConditionalDDPM:
    def __init__(self, T=50, hidden=64, lr=1e-3, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.T = T
        self.betas = cosine_beta_schedule(T).to(self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.model = MLP(dim_in=3, dim_cond=6, hidden=hidden).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

    def q_sample(self, x0, t, noise):
        ac = self.alphas_cumprod[t].unsqueeze(-1)
        return torch.sqrt(ac)*x0 + torch.sqrt(1-ac)*noise

    def p_losses(self, x0, cond, t):
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        pred = self.model(x_noisy, t, cond)
        return F.mse_loss(pred, noise)

    def fit(self, cart_targets, cond, epochs=2, batch=256):
        x = torch.tensor(cart_targets, dtype=torch.float32, device=self.device)
        c = torch.tensor(cond, dtype=torch.float32, device=self.device)
        n = x.shape[0]
        for _ in range(epochs):
            idx = torch.randperm(n, device=self.device)
            for i in range(0, n, batch):
                j = idx[i:i+batch]
                t = torch.randint(0, self.T, (j.shape[0],), device=self.device)
                loss = self.p_losses(x[j], c[j], t)
                self.opt.zero_grad(); loss.backward(); self.opt.step()

    @torch.no_grad()
    def sample(self, cond, steps=None):
        T = steps or self.T
        c = torch.tensor(cond, dtype=torch.float32, device=self.device)
        x = torch.randn((c.shape[0],3), device=self.device)
        for t in reversed(range(T)):
            tt = torch.full((c.shape[0],), t, device=self.device, dtype=torch.long)
            eps = self.model(x, tt, c)
            a_t = self.alphas[t]; b_t = self.betas[t]
            x = (1/torch.sqrt(a_t))*(x - b_t/torch.sqrt(1-self.alphas_cumprod[t])*eps)
            if t>0:
                x = x + torch.sqrt(b_t)*torch.randn_like(x)
        return x.cpu().numpy()
