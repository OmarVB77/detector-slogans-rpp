import sys, p02_transcribir as p
w = sorted(p.RAW.glob("rpp_*.wav"))
i, n = int(sys.argv[1]), int(sys.argv[2])
p.transcribir("base", None, w[i::n])
