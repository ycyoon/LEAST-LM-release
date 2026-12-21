.PHONY: all clean
TECTONIC ?= tectonic
all: main.pdf
main.pdf: main.tex artifact.tex body.tex appendix.tex limitations.tex values.tex references.bib acl.sty acl_natbib.bst $(wildcard tables/*.tex) $(wildcard figures/*.tex)
	$(TECTONIC) --keep-logs --keep-intermediates main.tex
clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf
