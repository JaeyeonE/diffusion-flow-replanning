# 개인 프로젝트 제안서

Jaeyeon Heo의 UNIST AI50201 Custom Project 제출용 문서다.

## Overleaf

`jyheo_proposal.zip`을 새 프로젝트로 업로드하고 `main.tex`를 pdfLaTeX로 컴파일한다. ZIP에는 본문, 참고문헌, 수업 템플릿의 `acl.sty`와 `acl_natbib.bst`가 포함되어 있다.

## 로컬 빌드

TeX 배포판을 설치한 환경에서 이 폴더 안에서 실행한다.

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## 파일

- `main.tex`: 제목, 초록, 팀 정보, 개인 기여와 협업 계획.
- `references.bib`: Diffusion Policy, DDIM, Flow Matching, robomimic의 참고문헌.
- `acl.sty`, `acl_natbib.bst`: 제공된 수업 템플릿의 원본 스타일 파일.

현재 문서는 Can을 우선 대상으로 삼고, 추가 태스크는 시간에 따른 확장 계획으로 설명한다.
