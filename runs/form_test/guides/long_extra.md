
---

# FORM in detail

Everything below comes from the FORM manual. Each program was run with FORM 5.0.2, and the text after it is what it printed.

## 1. Modules and order of work

The preprocessor reads a line, edits it and acts on `#` instructions at once. The compiler collects statements until a line that starts with `.`. Only then does the module run, on every term of every active expression. So:
- `#write`, `#if`, `#do` and `` `$x' `` see results only from modules that have already ended. Put `.sort` before them.
- In one module, `Local` comes before executable statements. To define a new expression after `id` statements, write `.sort` first.
- Declarations after executable statements also need a `.sort` before them.
- Expressions stay active from module to module, and later statements change all of them. `Skip F;` leaves F alone in this module; `Drop F;` removes it; `Hide F;` sets it aside.
- An expression used on the right side of `Local G = F^2;` must have been worked out in an earlier module.

```form
Symbols x,y;
Local F = (x+y)^2;
Local G = x;
.sort
Skip G;
Local H = F*G;
id y = 1;
Print;
.end
```
{{output}}

Here `F` and `H` were changed by the `id`, and `G` was skipped.

## 2. Declarations

- `Symbols x,y;` `Symbol x(:4);` drops every power of x above 4, which is the way to cut a power series. `Symbol x(-2:4);` gives both limits.
- `AutoDeclare Symbols a;` declares every name that starts with `a`. `Symbols x1,...,x9;` uses the triple dot.
- `CFunctions f(symmetric),h(antisymmetric),c(cyclesymmetric);` sort their arguments.
- `Tensors T(antisymmetric);` `Set small:a,b,c;`
- `Indices mu,nu;` have 4 dimensions. `Symbol D; Dimension D;` before `Indices` gives D dimensions, and `Indices i=3;` gives 3. A repeated index is summed: `d_(mu,mu)` becomes the dimension, and `p(mu)*q(mu)` becomes `p.q`.
- A missing semicolon after a declaration gives no error there: the next words are read as names.

## 3. Pattern matching

A wildcard symbol `x?` matches a symbol, a number or any scalar argument. An index wildcard matches indices, a vector wildcard `p?` matches vectors, and a function wildcard matches functions: declare the wildcard with the type it must match. The same wildcard used twice must match the same thing.

Built-in sets for a wildcard: `pos_`, `pos0_` (positive or zero), `neg_`, `neg0_`, `even_`, `odd_`, `int_`, `symbol_`, `number_`. A named set with a position: `x?aa[n]` gives the position n, and `bb[n]` picks the same position from another set.

```form
Symbols x,y,a,b,n,m;
CFunctions f,g,h;
Local F1 = f(a,b)*f(b,a);
Local F2 = f(1,2,3,4);
Local F3 = g(h(x,2)) + g(h(y,5));
Local F4 = f(a,a) + f(a,b);
id g(h(x?,n?)) = n*x;
id f(x?,x?) = h(x);
id f(x?,y?) = g(x)*g(y);
repeat id f(n?,?a) = n^2 + f(?a);
id f = 0;
Print;
.end
```
{{output}}

- A pattern may contain functions inside functions, as in `g(h(x?,n?))` above. All parts of the pattern must fit inside one term.
- The argument field `?a` can be empty. It is not allowed inside symmetric or antisymmetric functions.
- A pattern of only symbols is replaced as many times as it fits (`x^5` under `id x^2 = y;` is `x*y^2`). A pattern with functions is applied to every match at once, and its right side is not searched again. Use `repeat` for that.
- `id` followed by `also`: both patterns are taken from the original term, so `id x = y; also y = x;` swaps them. Two `id` statements would not.
- A product pattern joins factors: `repeat id f(x?)*f(y?) = f(x+y);`. A power of one function matches too, because `f(x)^2` is `f(x)*f(x)`.
- For noncommuting functions the factors in a pattern must stand next to each other.

Ordering with a commutation rule, until nothing is left to swap:

```form
Functions A,Ad;
Local F = A*Ad*A*Ad;
repeat id A*Ad = Ad*A + 1;
Print;
.end
```
{{output}}

Working inside arguments, also when functions are nested:

```form
Symbols x,y;
CFunctions f,g;
Local F = f(x + g(x)) + x;
Argument f;
  id x = y^2;
  Argument g;
    id x = 3;
  EndArgument;
EndArgument;
Print;
.end
```
{{output}}

## 4. Conditions and loops over terms

- `count(x,1,y,2)` is the weighted power of the term. `match(pattern)` counts matches. `occurs(x)` also looks inside arguments. `expression(F)` is true for terms of F. `coefficient` is the number in front.
- Combine with `&&` and `||`, and put each comparison in its own parentheses.
- `Discard;` removes the term. `Multiply x;` multiplies it. `while ( match(f(x?pos_)) ); ... endwhile;` repeats.
- A recursion needs a way to stop: limit the wildcard with `pos_`, or write the end values as separate `id` statements first.

```form
Symbols n,x,y;
CFunction fib;
Local F = fib(10);
Local G = (x+y)^5;
repeat;
  id fib(n?{0,1}) = n;
  id fib(n?) = fib(n-1) + fib(n-2);
endrepeat;
if ( expression(G) );
  if ( ( count(x,1) > 3 ) || ( count(y,1) == 3 ) ) Discard;
endif;
Print;
.end
```
{{output}}

## 5. Preprocessor

Preprocessor variables hold text. They are used between a backquote and a quote, and they can be nested: `` `a`i'' ``.
- `#define N "5"` creates; `#redefine N "6"` changes; `#undefine N` removes. `{...}` works only with integers, and `/` there is integer division.
- `#do i = 1,10,2` has a step. `#do v = {a,b,c}` goes over a list. `#do i = 5,1,-1` counts down. Loops can be nested, and the limits may use `` `i' ``.
- Loop text is repeated as text, so a loop can create names (``Local F`i' = ...;``), write `id` statements or contain `.sort`.
- To add to a sum in a loop, write the terms straight into one statement; the statement may run over many lines:

```form
Symbols x,y;
Local S =
#do i = 1,3
  #do j = `i',3
    + {`i'*`j'}*x^`i'*y^`j'
  #enddo
#enddo
  ;
#define P "1"
#do i = 1,4
  #redefine P "{`P'*`i'}"
#enddo
Local T = `P'*x;
Print;
.end
```
{{output}}

A recursion over expressions. Each step uses expressions from earlier modules, so each step ends with `.sort`:

```form
Symbol x;
Local P0 = 1;
Local P1 = x;
.sort
#do n = 2,4
  Skip;
  Local P`n' = 2*x*P{`n'-1} - P{`n'-2};
  .sort
#enddo
Drop P0,P1,P2,P3;
Print P4;
.end
```
{{output}}

- A loop that stops when a condition is met: start `#do i = 1,1`, and write `if ( match(...) ) redefine i "0";` before the `.sort` inside the loop.
- A procedure is text with parameters, used as `` `a' ``. Put it before its `#call`:

```form
Symbols x,y,n;
#procedure derive(v)
  id `v'^n? = n*`v'^(n-1);
#endprocedure
Local F = x^3*y + 5*x + y^2;
#call derive(x)
Print;
.end
```
{{output}}

The term `y^2` has x to the power 0, so it became 0. `x^n?` also matches power 0.

## 6. Dollar variables

A dollar variable holds a small expression, a number or an argument. It needs no declaration, but it must get a value before it is used.

| Written as | When it happens |
|---|---|
| `#$a = 5;` | at once, in the preprocessor |
| `$a = $a + 1;` | once for every term, when the module runs |
| `id f(x?$a) = ...;` | when the pattern matches |
| `` `$a' `` | pasted in as text, with the value at the moment the line is read |
| `$a` in a statement | read when the statement runs on a term |

So a value collected from terms is set up with `#$a = 0;`, changed in the module, and read after `.sort`. `$a` can be used in `id`, `Multiply`, `if` and `Local`. It is not a name for wildcards (`$a?` is an error), and it cannot have arguments.

```form
Symbols x,y;
Local F = 3*x^4*y + 7*x^2 - 2*y;
.sort
#$max = 0;
#$terms = 0;
$terms = $terms + 1;
if ( count(x,1) > $max ) $max = count_(x,1);
.sort
#write "highest power %$, terms %$",$max,$terms
Local G = F/x^`$max';
Local H = $max*y + $terms;
#if ( `$max' > 3 )
  Local K = 1;
#else
  Local K = 0;
#endif
Print;
.end
```
{{output}}

`$x = coeff_;` stores the coefficient of the term and `$x = term_;` the whole term. To take a whole expression, use `#$e = F;` after the `.sort` that ends F's module. To keep the value of one bracket, use `#$c = F[x^2];` after a module with `Bracket x;`.

## 7. Tables

A table is a function whose elements are replaced by what `Fill` gave them, at once and everywhere.
- `Table t(1:3,0:2);` has two indices with ranges. `CTable` is the same; `NTable` does not commute.
- `Table t(0:4,x?);` has a range and an extra argument, which `Fill t(2) = x^2;` can use. Do not write the argument in `Fill`.
- `Fill t(0) = 1,x,x^2;` fills t(0), t(1), t(2) in order.
- Options go before the name, with commas: `Table,sparse,t(2);` gives only the number of indices, `Table,zerofill,t(1:3);` and `Table,relax,t(1:3);` (undefined elements stay as they are).
- `Fill` right sides can use other elements of the table, so a recursion can be filled in a `#do` loop. Do not use an expression name there; use `` `$value' `` instead.

```form
Symbols x,n;
CFunction f;
Table c(0:5);
Fill c(0) = 1;
#do k = 1,5
  Fill c(`k') = c({`k'-1})*2 + 1;
#enddo
Table h(0:2,x?);
Fill h(0) = 1;
Fill h(1) = 2*x;
Fill h(2) = 4*x^2 - 2;
Table,sparse,m(2);
Fill m(1,7) = 10;
Symbol y;
Local F = c(5) + h(2,y) + m(1,7);
Local G = f(1) + f(3);
id f(n?) = c(n)*x^n;
Print;
.end
```
{{output}}

## 8. Brackets, coefficients and sums

```form
Symbols x,y,j;
CFunction acc;
Local F = (1+x+y)^3;
Bracket x;
.sort
Local C = F[x^2];
Local C0 = F[1];
Bracket x;
Print;
.sort
Drop C,C0;
Collect acc;
Print F;
.sort
Drop F;
Local E = sum_(j,0,4,x^j*invfac_(j));
Print E;
.end
```
{{output}}

- `AntiBracket x;` puts everything except x outside.
- `Print +s;` prints one term per line. `Format 80;` sets the line width, `Format rational;` is the default for numbers.
- `1/(x+1)` is not expanded. FORM keeps it as a denominator. For a series, replace it with a sum: `sum_(j,0,`N',sign_(j)*x^j)`.
- `PolyRatFun rat;` uses a function `rat(numerator,denominator)` as the coefficient, so fractions are added.
- `Factorize F;` factorizes an expression in the output, `FactArg f;` the arguments of f. `gcd_(a,b)`, `div_(a,b)` and `rem_(a,b)` work on polynomials.

## 9. Vectors, indices and traces

```form
Vectors p,q;
Indices mu,nu;
Symbol m;
Local A = p(mu)*q(nu)*d_(mu,nu) + d_(mu,mu);
Local T = (g_(1,p)+m*gi_(1))*g_(1,mu)*(g_(1,q)+m*gi_(1))*g_(1,mu);
trace4,1;
id p.q = 0;
Print;
.end
```
{{output}}

- The first argument of `g_` is the number of the spin line. Multiply in the order of the matrices. `g_(1,p,mu,q)` is a product on one line, and `gi_(1)` is the unit matrix, whose trace is 4.
- `g5_(1)` is gamma5 and is only allowed with `trace4`. `e_(mu,nu,rho,si)` is the antisymmetric tensor; `contract;` works out products of two of them.
- `Sum mu;` makes an index a dummy, so that terms which differ only in its name are added. `Sum n,1,2,3;` adds the values 1, 2 and 3.

## 10. When FORM reports an error

- "Undeclared variable": declare it, also the wildcards and the variable of `sum_`.
- "Statement out of order" or a message about a `Local` after executable statements: put `.sort` before it.
- "Undefined $-variable": give it a value with `#$x = 0;` first.
- A table element that is not defined, or an index outside the range: add the `Fill`, widen the range or use `zerofill`.
- A program that never ends: a `repeat` whose right side matches its own pattern again. Limit the wildcard.
- A result that did not change: the pattern is inside a function argument, or the wildcard has the wrong type.
