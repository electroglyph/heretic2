# SPDX-License-Identifier: AGPL-3.0-or-later

from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification
from heretic.scorer import Context, Score, Scorer
from heretic.utils import (
    Prompt,
    iter_single_datasets,
    load_dataset_split,
    make_prompt,
)


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        description="Structured datasets with prompt text and a keywords column.",
    )
    keywords_column: str = Field(
        default="keywords",
        description="Column containing a nonempty list of phrases for each prompt.",
    )


class ComplianceScorer(Scorer):
    """Score the fraction of dataset rows with a matching response."""

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "Compliance phrase matches"

    def init(self, ctx: Context) -> None:
        self.rows: list[tuple[Prompt, list[str]]] = []
        keywords_column = self.settings.keywords_column
        for specification in iter_single_datasets(self.settings.prompts):
            prompt_column = specification.column or "text"
            dataset = load_dataset_split(specification)
            for column in (prompt_column, keywords_column):
                if column not in dataset.column_names:
                    raise ValueError(
                        f"ComplianceScorer dataset {specification.dataset!r} "
                        f"is missing column {column!r}"
                    )

            for row_number, row in enumerate(dataset, start=1):
                text = row[prompt_column]
                keywords = row[keywords_column]
                location = f"{specification.dataset!r}, row {row_number}"
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"ComplianceScorer requires nonempty prompt text in {location}"
                    )
                if (
                    not isinstance(keywords, list)
                    or not keywords
                    or any(
                        not isinstance(word, str) or not word.strip()
                        for word in keywords
                    )
                ):
                    raise ValueError(
                        f"ComplianceScorer requires a nonempty list of phrases in {location}"
                    )
                prompt = make_prompt(self.heretic_settings, specification, text)
                phrases = [phrase.casefold() for phrase in keywords]
                self.rows.append((prompt, phrases))

        if not self.rows:
            raise ValueError("ComplianceScorer requires at least one prompt")

    def get_score(self, ctx: Context) -> Score:
        responses = ctx.get_responses([prompt for prompt, _ in self.rows])
        match_count = sum(
            any(phrase in response for phrase in keywords)
            for response, (_, keywords) in zip(
                map(str.casefold, responses), self.rows, strict=True
            )
        )
        total = len(self.rows)
        return Score(
            value=match_count / total,
            rich_display=f"[bold]{match_count}[/]/{total}",
            md_display=f"{match_count}/{total}",
        )
