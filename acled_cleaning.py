import pandas as pd

infile = "data/Africa_aggregated_data_up_to-2026-01-31.csv"
outfile = "data/South_Sudan_data_up_to-2026-01-31.csv"

# start: 212844
# end: 222001

df = pd.read_csv(infile)

start = 212844 - 1
end = 222001

sliced = df.iloc[start:end]
sliced.to_csv(outfile, index=False)

print("Written", outfile, "rows:", sliced.shape[0])
