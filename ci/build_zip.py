import zipfile, os, sys
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'photo_pose')
out = sys.argv[1]
os.makedirs(os.path.dirname(out), exist_ok=True)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(src)):
        if f.endswith('.py') or f.endswith('.toml'):
            z.write(os.path.join(src, f), f)
print(out, os.path.getsize(out))
