MAIN := main

.PHONY: all clean distclean

all:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).fdb_latexmk $(MAIN).fls $(MAIN).out
	rm -f build/$(MAIN).aux build/$(MAIN).bbl build/$(MAIN).blg build/$(MAIN).fdb_latexmk build/$(MAIN).fls build/$(MAIN).out
	latexmk -pdf -interaction=nonstopmode -file-line-error $(MAIN).tex

clean:
	latexmk -c $(MAIN).tex

distclean:
	latexmk -C $(MAIN).tex
