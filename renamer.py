from pathlib import Path

for i in range(26, 27):
    print(f"i = {i}")

    dir_path = Path(f'./Images/Camp_{i}')
    delimiter = '_'

    for p in dir_path.iterdir():
        if not p.is_file():
            continue
        parts = p.name.split(delimiter)
        if len(parts) <= 1:
            continue  # nothing to remove

        new_name = parts[-2]

        if (new_name == "L2A"):
            new_name = f"S2_{parts[-1]}"
        elif (new_name == "Moisture" or new_name == "True"):
            new_name = f"S2_{parts[-2]}_{parts[-1]}"
        elif (len(parts) >= 7 and parts[-7] == "Sentinel-1"):
            if (parts[-4] == "VV"):
                new_name = f"S1_VV.tiff"
            else:
                new_name = f"S1_VH.tiff"
        else:
            new_name = f"S2_{parts[-2]}.tiff"
        
        date = parts[0].split('-')
        new_name = f"{date[0]}-{date[1]}-{date[2]}_{new_name}"

        print(f"Would rename: {p.name} -> {new_name}")  # dry-run
        # To actually rename, uncomment:
        p.rename(p.with_name(new_name))
