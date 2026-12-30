import os

def main():
    import neuralqlearner
    outputdir = "output"
    rundircount = 0
    if not os.path.isdir("output"):
          os.mkdir("output")
    if not os.path.isdir("output/weights"):
            os.mkdir("output/weights")
    if not os.path.isdir("output/runs"):
            os.mkdir("output/runs")
    for _ in os.scandir(f"{outputdir}/runs"):
        rundircount+=1
    os.mkdir(f"output/runs/run{rundircount}")
    qlearner = neuralqlearner.Qlearning("output",rundircount)
    try:
        qlearner.train()
    finally:
        qlearner.enviroments.close()

if __name__ == '__main__':
    main()
