# FORM in short

FORM is a language for symbolic algebra. A program is a list of modules. Each module declares names, defines expressions, changes every term with statements, and ends with `.sort` (continue) or `.end` (last line).

## Rules
- Every statement ends with `;`. Lines that start with `#` (preprocessor) or `.` (module end) have no `;`. A line with `*` in the first column is a comment.
- Declare every name before use: `Symbols x,y,n;` `CFunctions f,g;` (commuting) `Functions A,B;` (noncommuting) `Vectors p,q;` `Indices mu,nu;`
- Names are case sensitive; keywords are not. Names that end in `_` are built in: `d_(mu,nu)`, `g_(1,mu)`, `i_`, `fac_`, `invfac_`, `binom_`, `sum_`, `sign_`.
- `Local F = (x+y)^2;` defines an expression. FORM expands products and adds equal terms by itself. There is no Expand or Simplify.
- Inside a module the order is: declarations, then `Skip`, `Drop`, `Hide` or `Collect`, then `Local`, then executable statements, then `Bracket` and `Print`, then `.sort` or `.end`.
- `Print;` prints the active expressions at the end of the module. `Print F;` prints one.
- A statement acts on each term separately. Terms are added only at `.sort` or `.end`.

## Substitution
- `id x = y+1;` replaces x. In a pattern, `?` after a name makes it a wildcard, and the right side uses the name without `?`:
  `id f(x?) = x^2;`, `id x^n? = x^(n+1)/(n+1);`, `id f(?a) = g(?a);` (`?a` is any number of arguments).
- `id x^2 = y;` turns x^5 into x*y^2. `id,only x^2 = y;` needs the exact power. `id,once` replaces one occurrence.
- Limit a wildcard with a set: `id f(n?pos_) = n*f(n-1);` `id f(n?{1,2}) = 0;` Exclude with `!`: `n?!{,0}` (write the comma).
- Repeat until nothing changes: `repeat id f(n?pos_) = n*f(n-1);` or `repeat; ... endrepeat;`
- `id` does not look inside function arguments. Use `Argument f; ... EndArgument;`, or `Multiply replace_(x,y);`, which replaces everywhere.

## Conditions
`if ( count(x,1) > 2 ) Discard;` or `if ( match(f(x?)) ); ... else; ... endif;`

## Preprocessor: text is edited before the code runs
- `#define N "5"` and use it as `` `N' `` (a backquote, then a quote). `{`N'+1}` calculates with integers.
- `#do i = 1,`N'` ... `#enddo`; `#if ( `i' > 2 )` ... `#else` ... `#endif`
- `#procedure name(a)` ... `#endprocedure`; `#call name(x)`

## Dollar variables
- `#$n = 3;` gives a value now. `$n = $n + 1;` runs once per term, when the module runs. Read a value that came from the terms after `.sort`, for example as `` `$n' ``.
- `id f(x?$v) = f(x);` stores the match in `$v`.

## Tables
`Table t(0:3);` then `Fill t(0) = 1;` for each element. `t(2)` is then replaced automatically. An element with no `Fill` is an error unless the table is declared `Table,zerofill,t(0:3);`. `Table,sparse,t(1);` has no range.

## Brackets and traces
- `Bracket x;` groups the output by powers of x. After `.sort`, `F[x^2]` is the coefficient of x^2.
- Trace of gamma matrices: `Local T = g_(1,mu)*g_(1,nu);` then `trace4,1;` (4 dimensions) or `tracen,1;` (n dimensions). `g_(1,p)` is p-slash and `p.q` is a dot product.

## Example
```form
Symbols x,n;
CFunction f;
#define N "4"
Local F = <f(1)*x^1>+...+<f(`N')*x^`N'>;
repeat id f(n?pos_) = n*f(n-1);
id f(0) = 1;
Bracket x;
Print;
.end
```
prints
```text
   F =
       + x * ( 1 )
       + x^2 * ( 2 )
       + x^3 * ( 6 )
       + x^4 * ( 24 );
```
