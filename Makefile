# Makefile - Projet RF (SharvitB2)
#
#   make         compile le programme principal  -> build/rf
#   make run     compile puis lance le programme (6 classes)
#   make test    compile et lance les tests      -> build/tests/...
#   make clean   supprime le dossier build/
#
# Sous Windows : utiliser `mingw32-make` (fourni avec MinGW/WinLibs) avec Git
# installe (les commandes mkdir -p / rm -rf viennent de Git).
# Seuls les fichiers modifies sont recompiles.

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Iinclude -MMD -MP
LDFLAGS  :=

# -static : evite l'erreur de DLL libstdc++ au lancement sous Windows/MinGW
# EXE : sous Windows, g++ ajoute ".exe" au nom de l'executable
EXE :=
ifeq ($(OS),Windows_NT)
    LDFLAGS += -static
    EXE := .exe
endif

BUILD := build

# Code de la bibliotheque : tous les .cpp de src/ (sous-dossiers compris)
LIB_SRC := $(wildcard src/*/*.cpp)
LIB_OBJ := $(LIB_SRC:%.cpp=$(BUILD)/%.o)

APP      := $(BUILD)/rf$(EXE)
TEST_SRC := $(wildcard tests/*.cpp)
TESTS    := $(TEST_SRC:%.cpp=$(BUILD)/%$(EXE))

.PHONY: all run test clean
# Garde les .o intermediaires (sinon make les supprime et recompile a chaque fois)
.SECONDARY:

all: $(APP)

$(APP): $(BUILD)/apps/main.o $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(BUILD)/tests/%$(EXE): $(BUILD)/tests/%.o $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDFLAGS)

# Compilation d'un .cpp en .o (le dossier de sortie est cree au besoin)
$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(APP)
	./$(APP)

test: $(TESTS)
	@for t in $(TESTS); do echo "== $$t"; ./$$t || exit 1; done

clean:
	rm -rf $(BUILD)

# Dependances vers les .h (generees par -MMD) : recompile si un en-tete change
-include $(wildcard $(BUILD)/*/*.d $(BUILD)/*/*/*.d)
