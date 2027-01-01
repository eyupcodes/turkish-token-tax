"""Allow ``python -m turkish_token_tax`` as an alternative to the ``ttt`` script."""

from turkish_token_tax.cli import app

app(prog_name="ttt")
