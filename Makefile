# Makefile - Projet RF (SharvitB2)
#
#   make         compile les programmes de apps/  -> build/check_data, build/experiments
#   make run     compile puis lance les experiences
#   make test    compile et lance les tests        -> build/tests/...
#   make rapport compile le rapport LaTeX -> rapport/rapport.pdf (latexmk requis)
#   make clean   supprime le dossier build/
#
# Sous Windows : utiliser `mingw32-make` (fourni avec MinGW/WinLibs) avec Git
# installe (les commandes mkdir -p / rm -rf viennent de Git).
# Seuls les fichiers modifies sont recompiles.

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Iinclude -Ithird_party -MMD -MP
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
# Code externe (libsvm, licence BSD) : compile avec la bibliotheque, sans nos avertissements
LIB_SRC += $(wildcard third_party/*/*.cpp)
LIB_OBJ := $(LIB_SRC:%.cpp=$(BUILD)/%.o)

# Un programme par fichier de apps/, un test par fichier de tests/
APP_SRC  := $(wildcard apps/*.cpp)
APPS     := $(APP_SRC:apps/%.cpp=$(BUILD)/%$(EXE))
TEST_SRC := $(wildcard tests/*.cpp)
TESTS    := $(TEST_SRC:%.cpp=$(BUILD)/%$(EXE))

.PHONY: all run test clean rapport
# Garde les .o intermediaires (sinon make les supprime et recompile a chaque fois)
.SECONDARY:

all: $(APPS)

$(APPS): $(BUILD)/%$(EXE): $(BUILD)/apps/%.o $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(TESTS): $(BUILD)/tests/%$(EXE): $(BUILD)/tests/%.o $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDFLAGS)

# Le code de third_party/ n'est pas le notre : on n'affiche pas ses avertissements
$(BUILD)/third_party/%.o: CXXFLAGS := -std=c++17 -O2 -w -MMD -MP

# Compilation d'un .cpp en .o (le dossier de sortie est cree au besoin)
$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(BUILD)/experiments$(EXE)
	./$<

test: $(TESTS)
	@for t in $(TESTS); do echo "== $$t"; ./$$t || exit 1; done

# Rapport : compile dans rapport/build/ puis copie le PDF final dans rapport/
rapport:
	cd rapport && latexmk -pdf -interaction=nonstopmode -outdir=build main.tex
	cp rapport/build/main.pdf rapport/rapport.pdf

clean:
	rm -rf $(BUILD)

# Dependances vers les .h (generees par -MMD) : recompile si un en-tete change
-include $(wildcard $(BUILD)/*/*.d $(BUILD)/*/*/*.d)
