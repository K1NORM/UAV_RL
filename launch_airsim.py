
"""
Start N AirSim (Unreal) instances, each with its own ApiServerPort, for parallel training.
 
    python launch_airsim.py --exe "C:/AirSim/Blocks/Blocks.exe" --n 10
    python launch_airsim.py --exe ./Blocks.sh --n 10 --offscreen --res 320 240
 
Instance i listens on port (port-base + i). Your own settings.json (cameras, etc.) is used
as the template; only ApiServerPort is overridden. Ctrl+C stops all instances.
"""
import argparse, json, os, subprocess, sys, time
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", default=None, help="path to a PACKAGED AirSim environment binary")
    p.add_argument("--uproject", default=None,
                   help="path to Blocks.uproject (source build, no packaging) - use with --editor")
    p.add_argument("--editor", default=None,
                   help="path to UE4Editor.exe / UnrealEditor.exe (used with --uproject, runs with -game)")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--port-base", type=int, default=41451)
    p.add_argument("--settings", default=os.path.join(os.path.expanduser("~"), "Documents", "AirSim",
                                                      "settings.json"),
                   help="template settings.json (default: ~/Documents/AirSim/settings.json)")
    p.add_argument("--res", type=int, nargs=2, default=[320, 240], metavar=("W", "H"),
                   help="window resolution (small = much less GPU memory)")
    p.add_argument("--offscreen", action="store_true", help="-RenderOffScreen (Linux / headless)")
    p.add_argument("--no-display", action="store_true",
                   help='set "ViewMode": "NoDisplay" (cameras still render for the API)')
    p.add_argument("--stagger", type=float, default=4.0, help="seconds between launches")
    p.add_argument("--out", default="airsim_settings", help="where to write the per-instance settings")
    a = p.parse_args()
    if not a.exe and not (a.uproject and a.editor):
        p.error("give either --exe (packaged build) or both --uproject and --editor (source build)")
 
    if os.path.exists(a.settings):
        with open(a.settings) as f:
            base = json.load(f)
    else:
        print(f"[warn] {a.settings} not found, using minimal settings")
        base = {"SettingsVersion": 1.2, "SimMode": "Multirotor"}
    os.makedirs(a.out, exist_ok=True)
 
    procs = []
    try:
        for i in range(a.n):
            s = dict(base)
            s["ApiServerPort"] = a.port_base + i
            if a.no_display:
                s["ViewMode"] = "NoDisplay"
            path = os.path.abspath(os.path.join(a.out, f"settings_{i}.json"))
            with open(path, "w") as f:
                json.dump(s, f, indent=2)
            if a.uproject:
                cmd = [a.editor, os.path.abspath(a.uproject), "-game", f"-settings={path}",
                       "-windowed", f"-ResX={a.res[0]}", f"-ResY={a.res[1]}", "-nosound"]
            else:
                cmd = [a.exe, f"-settings={path}", "-windowed",
                       f"-ResX={a.res[0]}", f"-ResY={a.res[1]}"]
            if a.offscreen:
                cmd.append("-RenderOffScreen")
            procs.append(subprocess.Popen(cmd))
            print(f"started instance {i} on port {a.port_base + i} (pid {procs[-1].pid})", flush=True)
            time.sleep(a.stagger)
        print(f"\n{a.n} instances running. Start training now. Ctrl+C here stops them all.")
        while any(pr.poll() is None for pr in procs):
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.terminate()
 
 
if __name__ == "__main__":
    sys.exit(main())
 