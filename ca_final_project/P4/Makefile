NVCC = nvcc
ARCH = sm_75
TARGET = main
SRC = main.cu

NVCCFLAGS = -O2 -arch=$(ARCH)

all:
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

ptx:
	$(NVCC) $(NVCCFLAGS) -ptx $(SRC) -o main.ptx

ptxas:
	$(NVCC) $(NVCCFLAGS) --ptxas-options=-v $(SRC) -o $(TARGET)

run:
	./$(TARGET)

profile:
	ncu --set basic ./$(TARGET)

clean:
	rm -f $(TARGET) main.ptx
