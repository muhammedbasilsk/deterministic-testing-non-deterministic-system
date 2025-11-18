"""
LLM-as-a-judge implementation using G-Eval approach.
Follows Single Responsibility Principle - only handles evaluation.
"""

import re
import json
from typing import List, Dict, Optional
from ..models.base import LLMProvider
from ..shared.models import EvaluationCriterion, EvaluationScore
from ..shared.exceptions import EvaluationError


class LLMJudge:
    """
    LLM-as-a-judge evaluator using G-Eval methodology.

    G-Eval uses LLMs with chain-of-thought reasoning to evaluate outputs
    based on specific criteria.
    """

    # Evaluation prompts for different criteria
    CRITERION_PROMPTS = {
        EvaluationCriterion.RELEVANCE: """
You are evaluating the RELEVANCE of an AI model's response.

Input Prompt: {input_prompt}
Expected Output: {expected_output}
Model Output: {model_output}

Please evaluate how relevant the model's output is to the input prompt and expected output.

Consider:
- Does the output address the main points of the prompt?
- Is the content on-topic?
- Does it align with what was expected?

Provide a score from 0 to 10 where:
- 0-2: Completely irrelevant
- 3-4: Mostly irrelevant with minor relevant points
- 5-6: Somewhat relevant but missing key points
- 7-8: Relevant with minor issues
- 9-10: Highly relevant and on-topic

Respond in JSON format:
{{"score": <number 0-10>, "reasoning": "<your detailed reasoning>"}}
""",

        EvaluationCriterion.COHERENCE: """
You are evaluating the COHERENCE of an AI model's response.

Input Prompt: {input_prompt}
Expected Output: {expected_output}
Model Output: {model_output}

Please evaluate how coherent and well-structured the model's output is.

Consider:
- Is the output logically organized?
- Do ideas flow smoothly?
- Is it easy to follow?
- Are there contradictions?

Provide a score from 0 to 10 where:
- 0-2: Incoherent, contradictory, or confusing
- 3-4: Poorly structured with major coherence issues
- 5-6: Somewhat coherent but could be better organized
- 7-8: Coherent and well-structured
- 9-10: Exceptionally coherent and clear

Respond in JSON format:
{{"score": <number 0-10>, "reasoning": "<your detailed reasoning>"}}
""",

        EvaluationCriterion.CORRECTNESS: """
You are evaluating the CORRECTNESS of an AI model's response.

Input Prompt: {input_prompt}
Expected Output: {expected_output}
Model Output: {model_output}

Please evaluate how correct the model's output is compared to the expected output.

Consider:
- Are the facts accurate?
- Does it match the expected output?
- Are there any errors or inaccuracies?
- Is the information reliable?

Provide a score from 0 to 10 where:
- 0-2: Incorrect or contains major errors
- 3-4: Mostly incorrect with some correct elements
- 5-6: Partially correct but has significant issues
- 7-8: Mostly correct with minor issues
- 9-10: Completely correct and accurate

Respond in JSON format:
{{"score": <number 0-10>, "reasoning": "<your detailed reasoning>"}}
""",

        EvaluationCriterion.COMPLETENESS: """
You are evaluating the COMPLETENESS of an AI model's response.

Input Prompt: {input_prompt}
Expected Output: {expected_output}
Model Output: {model_output}

Please evaluate how complete the model's output is.

Consider:
- Does it cover all necessary points?
- Is anything important missing?
- Is it comprehensive enough?
- Does it match the expected level of detail?

Provide a score from 0 to 10 where:
- 0-2: Missing most key information
- 3-4: Incomplete with major omissions
- 5-6: Covers basics but missing important details
- 7-8: Mostly complete with minor omissions
- 9-10: Fully complete and comprehensive

Respond in JSON format:
{{"score": <number 0-10>, "reasoning": "<your detailed reasoning>"}}
""",

        EvaluationCriterion.FLUENCY: """
You are evaluating the FLUENCY of an AI model's response.

Input Prompt: {input_prompt}
Expected Output: {expected_output}
Model Output: {model_output}

Please evaluate how fluent and natural the model's output is.

Consider:
- Is the language natural and fluent?
- Are there grammatical errors?
- Is it well-written?
- Does it read smoothly?

Provide a score from 0 to 10 where:
- 0-2: Very poor fluency with major errors
- 3-4: Poor fluency with frequent errors
- 5-6: Acceptable fluency with some errors
- 7-8: Good fluency with minor errors
- 9-10: Excellent, native-like fluency

Respond in JSON format:
{{"score": <number 0-10>, "reasoning": "<your detailed reasoning>"}}
"""
    }

    def __init__(self, judge_model: LLMProvider, temperature: float = 0.3):
        """
        Initialize the LLM judge.

        Args:
            judge_model: LLM provider to use as judge
            temperature: Temperature for judge model (lower = more consistent)
        """
        self.judge_model = judge_model
        self.temperature = temperature

    def evaluate(
        self,
        input_prompt: str,
        expected_output: str,
        model_output: str,
        criteria: List[EvaluationCriterion]
    ) -> List[EvaluationScore]:
        """
        Evaluate a model's output using LLM-as-a-judge.

        Args:
            input_prompt: Original input prompt
            expected_output: Expected output
            model_output: Actual model output
            criteria: List of criteria to evaluate

        Returns:
            List of evaluation scores

        Raises:
            EvaluationError: If evaluation fails
        """
        scores = []

        for criterion in criteria:
            try:
                score = self._evaluate_criterion(
                    input_prompt=input_prompt,
                    expected_output=expected_output,
                    model_output=model_output,
                    criterion=criterion
                )
                scores.append(score)
            except Exception as e:
                raise EvaluationError(
                    f"Failed to evaluate criterion {criterion.value}: {str(e)}"
                )

        return scores

    def _evaluate_criterion(
        self,
        input_prompt: str,
        expected_output: str,
        model_output: str,
        criterion: EvaluationCriterion
    ) -> EvaluationScore:
        """
        Evaluate a single criterion.

        Args:
            input_prompt: Original input
            expected_output: Expected output
            model_output: Actual output
            criterion: Criterion to evaluate

        Returns:
            Evaluation score for the criterion
        """
        # Get the appropriate prompt template
        prompt_template = self.CRITERION_PROMPTS.get(criterion)
        if not prompt_template:
            raise EvaluationError(f"No prompt template for criterion: {criterion}")

        # Format the prompt
        evaluation_prompt = prompt_template.format(
            input_prompt=input_prompt,
            expected_output=expected_output,
            model_output=model_output
        )

        # Get judge's evaluation
        try:
            judge_response = self.judge_model.generate(
                prompt=evaluation_prompt,
                temperature=self.temperature,
                max_tokens=500
            )

            # Parse the JSON response
            score_data = self._parse_judge_response(judge_response)

            return EvaluationScore(
                criterion=criterion,
                score=float(score_data["score"]),
                reasoning=score_data["reasoning"]
            )

        except Exception as e:
            raise EvaluationError(
                f"Judge model failed for criterion {criterion.value}: {str(e)}"
            )

    def _parse_judge_response(self, response: str) -> Dict:
        """
        Parse the judge's JSON response.

        Args:
            response: Raw response from judge model

        Returns:
            Dictionary with 'score' and 'reasoning'

        Raises:
            EvaluationError: If parsing fails
        """
        try:
            # Try to extract JSON from the response
            # Sometimes models include markdown code blocks
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                json_str = json_match.group(0)
                data = json.loads(json_str)
            else:
                data = json.loads(response)

            # Validate required fields
            if "score" not in data or "reasoning" not in data:
                raise ValueError("Response missing 'score' or 'reasoning'")

            # Validate score range
            score = float(data["score"])
            if not 0.0 <= score <= 10.0:
                raise ValueError(f"Score {score} out of range [0, 10]")

            return {
                "score": score,
                "reasoning": data["reasoning"]
            }

        except json.JSONDecodeError as e:
            raise EvaluationError(
                f"Failed to parse judge response as JSON: {response[:200]}..."
            )
        except (ValueError, KeyError) as e:
            raise EvaluationError(
                f"Invalid judge response format: {str(e)}"
            )
