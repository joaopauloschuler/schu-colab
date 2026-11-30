# ComfyUI from another computer

How to run ComfyUI on a Colab VM with schu-colab and open it in a browser on another computer of
the same local network.

- **The local computer** runs schu-colab and holds the SSH connection to the VM.
- **The other computer** has the browser.
- **The VM** is the Colab machine; the session is named `comfy1`.
- **The guest** is a VirtualBox virtual machine, when the local computer is one (last sections).

The forward listens on an address of the local computer that the other computer can reach; the
[`--bind` reference](#the---bind-reference) below lists the accepted addresses.

## Walkthrough

1. Create the session, with the GPU of your choice. It bills from now until step 9 (`schu-colab
   list` shows the rate).

   ```bash
   schu-colab new comfy1 --gpu L4               # or T4, G4, A100, H100; --high-mem for a High-RAM shape (not L4)
   ```

2. Install ComfyUI and the models. `--preset comfyui` clones ComfyUI into `/content/ComfyUI` with its
   requirements (without the torch lines) and the custom nodes of `--nodes`, each with its
   requirements. It downloads no model and does not start ComfyUI. Models come from a recipe of
   your own: an `hf` item per ungated file, with `dest` the ComfyUI model folder of its kind.

   ```bash
   printf 'hf:\n  - {repo: Comfy-Org/Qwen-Image, file: split_files/vae/qwen_image_vae.safetensors, dest: /content/ComfyUI/models/vae/}\n' > models.yaml
   schu-colab setup comfy1 --preset comfyui models.yaml
   schu-colab setup comfy1 --preset comfyui --nodes city96/ComfyUI-GGUF models.yaml   # the same, with a custom node
   ```

3. Start ComfyUI and forward its port on every address of the local computer. ComfyUI itself listens
   only on the VM's 127.0.0.1; the forward is what other computers reach. On a CPU session add
   `--cpu` to ComfyUI's command.

   ```bash
   schu-colab serve comfy1 --port 8188 --cwd /content/ComfyUI --bind 0.0.0.0 -- python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
   ```

   `serve` waits (up to 300 s) until port 8188 answers on the VM, then forwards it and prints
   `forwarded 0.0.0.0:L -> VM 127.0.0.1:8188`, one `http://ADDRESS:L/ (INTERFACE)` line per
   interface of the local computer with an IPv4 address (loopback left out),
   `this computer: http://127.0.0.1:L/`, and the warning. L is 8188
   when that port is free on the local computer, otherwise the next free one; the steps below assume
   8188. To bind one address only, give it instead of `0.0.0.0` (`--bind 192.168.1.20`).

4. Find the local computer's address on the other computer's network. It is one of the addresses
   step 3 printed; `ip -4 addr` lists all of them (an interface can have several):

   ```bash
   ip -4 -br addr        # one line per interface: name, state, address/prefix, e.g. enp0s3 UP 192.168.1.20/24
   ```

   Pick the one with the same prefix as the other computer's address (192.168.1.x in this example).
   Whether the other computer can reach it depends on the network (see
   [When the local computer is a VirtualBox guest](#when-the-local-computer-is-a-virtualbox-guest)).

5. Check on the local computer first, on the loopback address and on the network address:

   ```bash
   curl -sS --max-time 10 http://127.0.0.1:8188/system_stats
   curl -sS --max-time 10 http://192.168.1.20:8188/system_stats
   ```

   Each prints ComfyUI's JSON (`"system"`, `"devices"`); a failure prints curl's reason.
   `schu-colab forward comfy1 --list` shows `0.0.0.0:8188 -> VM 127.0.0.1:8188`.

6. On the other computer, open `http://192.168.1.20:8188/` (the address from step 4). When it does
   not load while step 5 worked, the network between the two computers stops it; when the local computer is a
   VirtualBox guest, see the next section.

7. Between uses:

   - `schu-colab keepalive comfy1` keeps the kernel active (browser traffic goes over SSH, which
     Colab does not count as activity). It also keeps the session billing.
   - The keepalive does not keep the forward: it uses `colab exec`, not SSH. The SSH master, with
     its forwards, ends 20 minutes after the last ssh call and the last connection through the
     forward close; a listening forward with no open connection does not keep it up.
   - Then the page of step 6 does not load, `schu-colab forward comfy1 --list` shows `no forwards` and step 8
     says the port is not forwarded. This makes the forward again, on a new master:

   ```bash
   schu-colab forward comfy1 8188 --bind 0.0.0.0
   ```

8. Close the port when you are done with it:

   ```bash
   schu-colab forward comfy1 8188 --cancel
   ```

   A forward outlives the job it points to: `job kill` does not cancel it, `forward NAME PORT
   --cancel` does. ComfyUI goes on running on the VM; `schu-colab forward comfy1 8188` makes it
   reachable from the local computer only.

9. Stop the session. It bills until this command; `stop` also ends the keepalive, the SSH master and
   every forward of the session.

   ```bash
   schu-colab stop comfy1
   schu-colab cost comfy1
   ```

## The `--bind` reference

- `--bind` takes an IPv4 address of the local computer or `0.0.0.0`, which stands for all of them.
- Use it only on a network you trust and only while needed: the port has no login.
- A host name, an IPv6 address, a multicast, broadcast or reserved address, or an address the local computer does not have is refused.
- `serve --bind` refuses a bad address before the job starts.
- A local port below 1024 needs root on the local computer; give `--local` 1024 or more.
- The command prints a warning and the URLs for other computers; `--json` carries them in `warning` and `lan_urls`.
- `schu-colab forward NAME PORT --cancel` closes the port again.

## When the local computer is a VirtualBox guest

The other computer reaches the forward only when it can reach the local computer at the bound
address. A guest behind NAT, or a container, cannot be reached without a port-forward rule or
bridged networking.

**Recognising NAT.** In a VirtualBox guest with a NAT adapter, `ip -4 -br addr` shows `10.0.2.15/24`
(the default address of VirtualBox NAT) and `ip route` shows `default via 10.0.2.2`. That network
exists only between the guest and VirtualBox: the other computer cannot ping or open 10.0.2.15,
though step 5 works inside the guest.

**VirtualBox, option A: a NAT port-forward rule.** Run `VBoxManage` on the VirtualBox host, not in
the guest. The rule is `NAME,PROTOCOL,HOST-IP,HOST-PORT,GUEST-IP,GUEST-PORT`. Put the host's LAN
address in HOST-IP (192.168.1.10 below), so the host listens only there; an empty HOST-IP
(`comfyui,tcp,,8188,,8188`) makes it listen on every address of the host. An empty GUEST-IP means
the address VirtualBox's DHCP gave the guest (10.0.2.15 by default).

```bash
VBoxManage controlvm "GUEST NAME" natpf1 "comfyui,tcp,192.168.1.10,8188,,8188"    # the guest is running
VBoxManage modifyvm "GUEST NAME" --natpf1 "comfyui,tcp,192.168.1.10,8188,,8188"   # the guest is powered off
VBoxManage showvminfo "GUEST NAME" --machinereadable | grep '^Forwarding'         # the rules (Windows host: | findstr Forwarding)
VBoxManage controlvm "GUEST NAME" natpf1 delete comfyui                           # remove it (running guest)
VBoxManage modifyvm "GUEST NAME" --natpf1 delete comfyui                          # remove it (powered off)
```

In the VirtualBox window the same rule is under Settings → Network → Adapter 1 (Attached to: NAT)
→ Advanced → Port Forwarding. VirtualBox delivers the connections to the guest's NAT address,
10.0.2.15, not to its 127.0.0.1, so the guest's forward must listen there: `--bind 0.0.0.0` or
`--bind 10.0.2.15`; the default 127.0.0.1 is not reached by the rule. The other computer then opens
`http://192.168.1.10:8188/`, the VirtualBox host's address on the network, not the guest's.

**VirtualBox, option B: a bridged adapter.** Settings → Network → Adapter 1 → Attached to: Bridged
Adapter, Name: the host's network interface (or, powered off, `VBoxManage modifyvm "GUEST NAME" --nic1
bridged --bridgeadapter1 HOST-INTERFACE`). The guest then gets its own address on the network
(`ip -4 -br addr` shows it), and the walkthrough applies as written, with that address.

## Without `--bind`: an ssh forward from the other computer

A safer way needs no `--bind`: when the local computer runs an SSH server, the other computer makes
its own forward to the local computer's default 127.0.0.1 forward:

```bash
ssh -L 8188:127.0.0.1:8188 USER@LOCAL-COMPUTER    # run on the other computer, then open http://127.0.0.1:8188 there
```

Only someone who can log in to the local computer reaches the service that way.
