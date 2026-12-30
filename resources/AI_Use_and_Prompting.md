---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

```{contents}
:local:
:depth: 2
```

# Using AI: Levels and Prompting

Generative AI tools like Copilot, ChatGPT, Claude and Gemini are already good at writing Pyomo code, and the quality of that code will continue to improve. However, these tools are much less reliable at deciding what should be optimized, what the constraints actually are, and whether the number that comes back from the solver makes sense. These three questions are exactly what this course is about, and the skills needed to answer them are also what an employer will pay for once writing the code is essentially free.

For this reason the course does not ban AI, and we will not pretend that you are not using it. Instead, we ask you to use it **deliberately**, which means a little where the goal is to build a skill that you will need without AI, a lot where the goal is to solve a hard problem well, and always in a way that you can check and explain. This page describes how much AI to use in each part of the course, how to prompt a model for optimization work so that the output helps and does not mislead, and what to write down about how AI was used.

:::{admonition} The rules, in brief
:class: important

- AI tools are **permitted on all open-resource work**: homework, project milestones, the Write Your Own Problem assignments and peer reviews.
- They are **prohibited during the two proctored quizzes**, which are closed resource.
- **You are responsible for everything you submit**, including every mistake a model made for you.
- **Say how you used AI** on every assignment where you used it (see {ref}`ai-disclosure` below).
- Work that reads as pasted, generic "AI slop" is graded at a **50% penalty** the first time, whether or not AI wrote it, and at zero after that.

The syllabus (Plagiarism, Cheating, and Generative AI Policy) is the authority; this page explains how to work within it.
:::

## How much to use, part by part

Every homework has the same three parts, and each part has an expected level of AI use. These levels are guidance, since nobody polices them and there is no way to tell whether you asked a model about a Part A question. However, they are worth following because there is evidence that relying on AI during practice can cost you the skill you are trying to build. In a field experiment with about 1,000 high-school math students, the students given unrestricted GPT-4 access during practice did much better on the practice problems, but once access was removed they did 17% worse than students who never had it, while a tutor-style version with guardrails largely avoided the harm [1]. If you skip building these skills now, your ability to carry the tools from this course over to real problems or to research will suffer. When you do want AI help on a Part A problem, the tutor modes described in {ref}`ai-privacy`, which ask questions and give hints instead of answers, are the closest match to the tutor in that study.

| Part | Level | Good uses | Not the point |
|---|---|---|---|
| **A — Skill Checks** | **Minimal.** Write it yourself. | Explaining an error message or a Pyomo concept you have already tried to use; asking for a hint rather than an answer, or working through it with a tutor mode. | Pasting the question and submitting the answer. These are the skills you will need to use the tools on your own problems later. |
| **B — Visualization** | **Moderate.** You formulate; AI helps you build. | Plotting code, debugging, vectorizing a sweep, making a figure legible. | Letting the model decide what to plot or what the plot means. The interpretation is the graded part. |
| **C — Open Ended** | **Expected.** Use it as a collaborator. | Exploring alternative formulations, writing and refactoring the model, sanity checks, drafting and critiquing your argument. | Accepting its formulation or conclusion without checking it. You are graded on judgment, and the AI log shows how you exercised it. |

Project milestones and the Write Your Own Problem assignments work like Part C, so you should use AI as much as it helps, check everything, and say what you did. A homework may also adjust its own levels, and if it does the homework will say so.

## Prompting for optimization work

Most of the bad AI output in this course comes from vague prompts. For example, a model asked to "optimize my reactor" will typically invent a reactor along with the parameters, pick an unintended formulation, and then report an answer with complete confidence. The habits described below are designed to prevent this, and each one is either recommended in the guides written by AI vendors or supported by published studies of these tools (the sources are listed at the end of the page). Most of these studies tested 2023–2024 models, and newer models do better on the benchmarks; however, none of the studies found a reason to skip the checks.

### 1. Give it your formulation, not your problem

The guides from the vendors all start with the same basic recommendation, which is to give the model clear and explicit instructions, the necessary context, and constraints on what should be produced [2–4]. Anthropic's guide compares this to briefing a brilliant new employee who knows nothing about the project [2]. In the case of optimization, this means writing the model down first (on paper or in markdown) with the sets, the parameters and units, the decision variables with bounds and types, the objective (minimize or maximize), and the constraints. Then you can ask for code that implements *that* formulation.

There is also a second reason to do the formulation yourself. Current models formulate short textbook LP word problems well [5]. However, they struggle on realistic problems with many interacting constraints. In published benchmarks, prompting GPT-3.5 or GPT-4 directly gave a correct model for under half of the problems, and for under 10% of the hardest set [6, 7]. The systems that did best first wrote the problem out in a structured form (the parameters, then each constraint and the objective in mathematical notation) before writing any code, and even then most of their remaining failures were modeling errors rather than coding errors [7]. In other words, the formulation is the hard part, and this is why it is what the course grades.

A weak prompt:

```text
Write Pyomo code to find the cheapest way to run my three compressors.
```

A strong prompt:

```text
Implement exactly this model as a Pyomo ConcreteModel
(Pyomo 6.11, Python 3.10).

Sets: compressors I = {A, B, C}.
Parameters: cost c[i] in $/kWh = {A: 0.08, B: 0.09, C: 0.11};
  capacity u[i] in kW = {A: 400, B: 300, C: 500};
  required duty D = 900 kW.
Variables: load x[i] >= 0, continuous, kW.
Objective: minimize sum_i c[i] * x[i].
Constraints: sum_i x[i] = D; x[i] <= u[i] for each i.

Solve with pyo.SolverFactory('appsi_highs'). Check the termination
condition before reading any values, and stop with a clear message
if it is not optimal. Then print each x[i], the objective, and the
residual of every constraint. Do not change the formulation; if you
think it is wrong, say so separately after the code.
```

Notice that the strong prompt names the solver, asks for the checks you would want anyway, and tells the model not to "improve" your model silently. When a model tries to fix something it will sometimes add bounds, relax an integer variable or flip the objective sense, and you will not notice unless you asked it not to.

### 2. Tell it what is installed, and show it the real error

Models learn libraries from many years of older code, so they tend to reproduce outdated usage. In a study of code completion across eight Python libraries, models continued older code with deprecated functions 70–90% of the time, and a short hint naming the current function fixed many of these cases [8]. For Pyomo, this typically shows up as calls to solvers like `glpk`, `gurobi` or `cplex`, which are not available in the Vocareum image. You should tell the model which solvers you have: **`appsi_highs`** (LP, MILP), **`ipopt`** (NLP), **`cbc`** (MILP), and **`couenne`** and **`bonmin`** (MINLP). When the code fails, paste the actual error message and traceback instead of describing it. Feeding execution results back to a model is one of the few reliable ways to get it to fix its own code [9, 10]. If it keeps using an old interface, you can also paste the relevant page of the current [Pyomo documentation](https://pyomo.readthedocs.io).

### 3. Describe data by its schema, not by pasting it

If you are working with a dataset, give the model the column names, units, number of rows and a few example rows. This is enough context to get working code [2–4], and it also keeps long files and anything sensitive out of the conversation (see {ref}`ai-privacy`) and keeps you honest about what the data actually contain. You should never let a model fill in a missing parameter with a "typical value" unless you asked for one and can cite where it came from.

### 4. Check the work yourself, with the solver and by hand

Code that looks right is often wrong. When a standard code-generation benchmark was expanded with 80 times more tests, the new tests caught enough previously undetected errors to cut the measured success rates by up to 29% [11]. Similarly, in a study of 517 programming questions, 52% of ChatGPT's answers contained incorrect information, and users missed this 39% of the time [12]. Unfortunately, asking the model to check itself does not solve the problem, since without external feedback models do not reliably correct their own reasoning and sometimes make it worse [10]. In this course the external feedback comes from the solver and from your own checks:

- **Status first.** Read the termination condition before any value: `res.solver.termination_condition`, or `pyo.check_optimal_termination(res)`, which is `True` only for an optimal result (see the Pyomo recipe [13]). "Infeasible", "unbounded" or "maxIterations" means the numbers printed after it are meaningless. Code that prints a solution without checking the status is a bug, even if it looks right.
- **A case you can do by hand.** Shrink the problem (two variables, one constraint) until you know the answer, and check that the code gets it.
- **Units and magnitudes.** Is a compressor really using 96,000 kW? Is that profit per day or per year?
- **Feasibility of the answer.** Plug the solution back into every constraint yourself. Read the bounds the model actually set, not the ones you meant.
- **Global or local.** Ipopt is a local solver: it looks for a local optimum, and for a nonconvex problem that need not be the global one [14]. Its "optimal" means locally optimal. Try several starting points or a global solver (`couenne`, `bonmin` for mixed-integer) before calling an answer "the" optimum, and do not believe a model that calls an Ipopt result global.

### 5. Ask for alternatives, without leading the witness

Models tend to agree with the person asking. Deployed assistants consistently shift their answers toward a view that the user has stated [15], so asking something like "my formulation is right, isn't it?" is close to useless. Instead, you should ask open questions such as "Give me two other ways to formulate this constraint", "What could make this model infeasible?", or "What is the strongest argument against this conclusion?" Then you can decide for yourself, using evidence from your own runs.

### 6. Know the usual failure modes

When AI-written optimization code goes wrong in this course, the cause is usually one of the following:

- the objective sense is flipped (`maximize` where you meant `minimize`);
- a strict inequality (`<`), which Pyomo rejects, or a constraint written as a Python `if`;
- integer variables declared continuous, or binaries never linked to the quantities they switch on;
- a Pyomo expression where a number was needed (assign `float(pyo.value(m.obj))`, not `m.obj`);
- the termination condition never checked, so an infeasible model "returns" stale values;
- an outdated solver or function name (section 2);
- invented parameter values, data or references. In one study, 55% of the references GPT-3.5 produced and 18% of those from GPT-4 did not exist, and many real ones had errors [16]. Look up every reference a model gives you.

(ai-privacy)=
## Which tools to use, and what not to paste

The course does not provide AI tools, and you do not need to pay for one, since the free versions of the major tools are enough for everything in this course. Georgia Tech keeps an AI register that lists the tools OIT has reviewed and whether each one is approved for use with Institute data [17]. As of December 2026 it lists Claude, ChatGPT Edu, Gemini, NotebookLM and Microsoft Copilot Chat as approved, and DeepSeek, Grok and Perplexity as denied. Approval means that the version GT reviewed passed a security review (ChatGPT Edu, for example, is not the free consumer ChatGPT), and it does not mean that GT gives you a license, so check the register and your own account before relying on a particular tool. The GT-licensed Microsoft Copilot, which you sign in to with your GT account, comes with commercial data protection, and GT data is not used to train the model [18].

For Part C and the project we recommend a general-purpose coding assistant that can read your files and run your code, such as GitHub Copilot, Claude Code, OpenAI Codex or Gemini CLI. These tools suit the write-run-fix loop in section 2, because they run the code and see the real error messages themselves.

For Part A, the three major chat tools each have a tutor mode that asks guiding questions and gives hints instead of answers: study mode in ChatGPT [19], Learning mode in Claude [20] (introduced for Claude for Education, so availability depends on your plan) and Guided Learning in Gemini [21]. These are in the same spirit as the tutor that avoided the harm in the field experiment [1], but that study used its own tutor and did not test these products.

What you paste matters more than which tool you use:

- **Prefer the approved tools**, and keep to their approved scope. No tool on the register is approved for sensitive data, such as Social Security numbers or health records [17, 22].
- **With any other tool, enter only material that is public or your own work.** That rules out other people's work (including a classmate's submission you are peer reviewing, which is theirs to share and yours to read, not a model's), unpublished data from a groupmate's or a lab's research, and anything containing personal information.
- **Do not use tools GT has denied.** DeepSeek, for example, is prohibited for any Institute-related work [22].
- Do not paste course quiz questions anywhere, during or after a quiz window.

(ai-disclosure)=
## What to write down

The syllabus asks for an acknowledgment of AI use on each assignment where AI was used, similar to what scientific journals now ask of authors [23]. The acknowledgment should be short and specific.

**Parts A and B, project milestones:** one or two sentences at the end of the notebook or report, e.g. "I used Copilot to debug the meshgrid in B1 and to fix the colorbar label; the formulation and interpretation are mine." If you used none, say "No AI used."

**Part C: an AI log.** A short markdown cell (or table) with three to five entries, each saying:

1. what you asked for (paraphrase the prompt; no need to paste it);
2. what came back that was wrong, incomplete or not what you intended; and
3. how you caught it and what you changed.

For example:

| Asked for | What was wrong | How I caught it / fixed it |
|---|---|---|
| Pyomo model of my scheduling formulation | Declared `y` as continuous in [0, 1] | Solution had fractional machines; changed to `within=pyo.Binary` |
| Contour plot of the objective | Evaluated the function on a transposed grid | The solver's optimum sat off the valley of the plot; evaluated one grid point by hand, fixed the array order |

You do not have to write the log or the one-line note by hand. At the end of a session, ask the assistant to summarize what you asked for, what it got wrong and how it was fixed, in the format above; a coding assistant can often add it to the notebook directly. Then read it and correct anything it got wrong, since you are responsible for the log like everything else you submit.

A log with entries like these is worth more than a log claiming the model was always right, since entries like these show that the output was being checked. If no AI was used in Part C, simply write "No AI used" in place of the log. Peer graders are asked to check that the log exists and is specific, and the grade does not depend on how much AI the log records.

## For peer graders

When you grade a Part C, the AI log should be treated as evidence of the author's judgment. Generic writing ("leveraging advanced optimization to balance efficiency and cost") without any numbers from the student's own runs is what the slop penalty is for, regardless of whether a person or a model wrote the text. On the other hand, a specific argument that has been checked earns full marks, no matter how much help went into writing it.

## References

1. H. Bastani, O. Bastani, A. Sungu, H. Ge, Ö. Kabakcı and R. Mariman, "Generative AI without guardrails can harm learning: evidence from high school mathematics", *Proceedings of the National Academy of Sciences* 122(26), e2422633122 (2025). https://doi.org/10.1073/pnas.2422633122
2. Anthropic, "Prompting best practices" (sections "Be clear and direct" and "Add context to improve performance"), Claude documentation. https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
3. OpenAI, "Prompt engineering", OpenAI API documentation. https://developers.openai.com/api/docs/guides/prompt-engineering
4. Google, "Prompt design strategies", Gemini API documentation. https://aistudio.google.com/docs/prompting-strategies
5. R. Ramamonjison, T. T. Yu, R. Li, H. Li, G. Carenini, B. Ghaddar, S. He, M. Mostajabdaveh, A. Banitalebi-Dehkordi, Z. Zhou and Y. Zhang, "NL4Opt competition: formulating optimization problems based on their natural language descriptions", *Proceedings of the NeurIPS 2022 Competitions Track*, PMLR 220, 189–203 (2023). arXiv:2303.08233
6. Z. Xiao, D. Zhang, Y. Wu, L. Xu, Y. J. Wang, X. Han, X. Fu, T. Zhong, J. Zeng, M. Song and G. Chen, "Chain-of-Experts: when LLMs meet complex operations research problems", *International Conference on Learning Representations (ICLR)* (2024). https://proceedings.iclr.cc/paper_files/paper/2024/hash/d45ee77826332c100a1e15f7765b99ff-Abstract-Conference.html
7. A. AhmadiTeshnizi, W. Gao and M. Udell, "OptiMUS: scalable optimization modeling with (MI)LP solvers and large language models", *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 577–596 (2024). arXiv:2402.10172
8. C. Wang, K. Huang, J. Zhang, Y. Feng, L. Zhang, Y. Liu and X. Peng, "LLMs meet library evolution: evaluating deprecated API usage in LLM-based code completion", *IEEE/ACM International Conference on Software Engineering (ICSE)* (2025). arXiv:2406.09834
9. X. Chen, M. Lin, N. Schärli and D. Zhou, "Teaching large language models to self-debug", *International Conference on Learning Representations (ICLR)* (2024). arXiv:2304.05128
10. J. Huang, X. Chen, S. Mishra, H. S. Zheng, A. W. Yu, X. Song and D. Zhou, "Large language models cannot self-correct reasoning yet", *International Conference on Learning Representations (ICLR)* (2024). arXiv:2310.01798
11. J. Liu, C. S. Xia, Y. Wang and L. Zhang, "Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation", *Advances in Neural Information Processing Systems (NeurIPS)* 36 (2023). arXiv:2305.01210
12. S. Kabir, D. N. Udo-Imeh, B. Kou and T. Zhang, "Is Stack Overflow obsolete? An empirical study of the characteristics of ChatGPT answers to Stack Overflow questions", *Proceedings of the CHI Conference on Human Factors in Computing Systems*, 1–17 (2024). https://doi.org/10.1145/3613904.3642596
13. Pyomo documentation, "Solver Recipes: Accessing Solver Status". https://pyomo.readthedocs.io/en/latest/howto/solver_recipes.html
14. A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming", *Mathematical Programming* 106, 25–57 (2006). https://doi.org/10.1007/s10107-004-0559-y. See also the Ipopt documentation, https://coin-or.github.io/Ipopt/
15. M. Sharma, M. Tong, T. Korbak, D. Duvenaud et al., "Towards understanding sycophancy in language models", *International Conference on Learning Representations (ICLR)* (2024). arXiv:2310.13548
16. W. H. Walters and E. I. Wilder, "Fabrication and errors in the bibliographic citations generated by ChatGPT", *Scientific Reports* 13, 14045 (2023). https://doi.org/10.1038/s41598-023-41032-5
17. Georgia Tech Office of Information Technology, "Institutional AI Register: Tool Availability by Security Review Status" (viewed December 30, 2026). https://oit.gatech.edu/ai/tools
18. Georgia Tech News Center, "Georgia Tech accelerates access to generative AI tools, issues official guidance on AI use" (March 25, 2024). https://www.news.gatech.edu/news/2024/03/25/georgia-tech-accelerates-access-generative-ai-tools-issues-official-guidance-ai-use
19. OpenAI, "Introducing study mode" (July 29, 2025). https://openai.com/index/chatgpt-study-mode/
20. Anthropic, "Introducing Claude for Education" (April 2, 2025), which introduced Learning mode. https://www.anthropic.com/news/introducing-claude-for-education
21. Google, "Guided Learning in Gemini: from answers to understanding" (August 6, 2025). https://blog.google/outreach-initiatives/education/guided-learning/
22. Georgia Tech Office of Information Technology, "Guidance related to AI". https://oit.gatech.edu/ai/guidance
23. "Tools such as ChatGPT threaten transparent science; here are our ground rules for their use", editorial, *Nature* 613, 612 (2023). https://doi.org/10.1038/d41586-023-00191-1

:::{admonition} How this page was written
:class: note

This page was drafted with Claude Code from the course's AI policy and the instructors' decisions about AI levels, then reviewed by the instructors. The references were found and checked against their DOIs and arXiv records with AI assistance, following the advice in section 6. Its advice is what we would give in office hours. If something here does not match your experience with these tools, tell us on Piazza; this page will change as the tools do.
:::
