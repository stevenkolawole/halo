"""Check the one-line claims in the guides that have no printed example: run each in FORM and compare the result."""
import re, sys
from run_form import FormRunner

run = FormRunner(sys.argv[1], 1)
HEAD = "#-\nOff Statistics;\nSymbols x,y,n,a,b,c,j;\nCFunctions f,g;\nFunctions A,B,C;\nIndices mu,nu;\nVectors p,q;\n"
CLAIMS = [
    ("Symbols z(:4);\nL F=(1+z)^6-1-6*z-15*z^2;", "20*z^3+15*z^4"),
    ("AutoDeclare Symbols u;\nL F=ua+ub-ua;", "ub"),
    ("Symbol D;\nDimension D;\nIndices r;\nL F=d_(r,r);", "D"),
    ("Indices r=3;\nL F=d_(r,r)+p(mu)*q(mu);", "3+p.q"),
    ("CFunctions s(symmetric),t(antisymmetric);\nL F=s(b,a)+t(b,a);", "s(a,b)-t(a,b)"),
    ("L F=x^5;\nid x^2=y;", "x*y^2"), ("L F=x^2+x^3;\nid,only x^2=y;", "y+x^3"), ("L F=f(1)*f(2);\nid,once f(n?)=1;", None),
    ("L F=f(0)+f(2);\nid f(n?!{,0})=n;", "2+f(0)"), ("L F=f(1)+f(3);\nid f(n?{1,2})=0;", "f(3)"),
    *[(f"L F=f({yes})+f({no});\nid f(n?{s})=0;", f"f({no})") for s, yes, no in
      (("pos_", 1, 0), ("pos0_", 0, -1), ("neg_", -1, 0), ("neg0_", 0, 1), ("even_", 2, 3), ("odd_", 3, 2), ("int_", 3, "1/2"),
       ("number_", "1/2", "a"), ("symbol_", "a", 2))],
    ("Set aa:a,b;\nSet bb:x,y;\nL F=f(b);\nid f(c?aa[n])=n*bb[n];", "2*y"),
    ("L F=x+2*y;\nid x=y;\nalso y=x;", "y+2*x"), ("L F=f(a)^2*f(b);\nrepeat id f(x?)*f(y?)=f(x+y);", "f(b+2*a)"),
    ("L F=A*C*B;\nid A*B=1;", "A*C*B"), ("L F=f(x)*x;\nMultiply replace_(x,y);", "f(y)*y"), ("L F=f(x)*x;\nid x=y;", "f(x)*y"),
    ("L F=f(x)+y;\nif ( occurs(x) ) Discard;", "y"), ("L F=x*f(2);\nwhile ( match(f(n?pos_)) );\nid f(n?)=x*f(n-1);\nendwhile;\nid f(0)=1;", "x^3"),
    ("L F=3*x+5*y;\nif ( coefficient > 4 ) Discard;", "3*x"),
    ("L F=0\n#do v = {a,b,c}\n+`v'\n#enddo\n;", "a+b+c"), ("L F=0\n#do i = 5,1,-2\n+x^`i'\n#enddo\n;", "x+x^3+x^5"),
    ("L F=x^5;\n#do i = 1,1\nid,once x=y;\nif ( count(x,1) > 0 ) redefine i \"0\";\n.sort\n#enddo", "y^5"),
    ("#define a1 \"7\"\n#define i \"1\"\nL F=`a`i''+{7/2};", "10"),
    ("L F=x;\n$w=3;\nMultiply $w;\nid x=$w*y;", "9*y"), ("L F=7*x;\n$w=coeff_;\nMultiply $w;", "49*x"),
    ("L F=7*x;\n$w=term_;\nMultiply $w;", "49*x^2"), ("L G=(1+x)^2;\nBracket x;\n.sort\n#$w=G[x];\nDrop G;\nL F=$w*y;", "2*y"),
    ("L F=f(a);\nid f(c?$w)=f(c);\n.sort\nL G=`$w';\nDrop F;", "!"),
    ("Table t(0:2);\nFill t(0)=1,x,x^2;\nL F=t(2)+t(1);", "x+x^2"), ("Table,zerofill,t(1:3);\nFill t(1)=x;\nL F=t(1)+t(2);", "x"),
    ("Table,relax,t(1:3);\nFill t(1)=x;\nL F=t(1)+t(2);", "x+t(2)"), ("Table t(1:3);\nFill t(1)=x;\nL F=t(1)+t(2);", "!"),
    ("L F=x^2*g(y)+x;\nAntiBracket x;\n.sort\nL G=F[g(y)];\nid x=x;", None), ("L F=1/(x+1);", "1/(1+x)"),
    ("CFunction rat;\nPolyRatFun rat;\nL F=rat(1,x)+rat(1,x+1);", "rat(2*x+1,x^2+x)"),
    ("L F=gcd_(x^2-1,x^2+2*x+1)+div_(x^2-1,x-1)+rem_(x^2,x-1);", "3+2*x"), ("L F=f(x^2-1);\nFactArg f;", "f(x-1,x+1)"),
    ("Symbols z;\nL F=g_(1,p,mu,q,mu);\ntrace4,1;", "-8*p.q"), ("L F=gi_(1);\ntrace4,1;", "4"),
    ("Indices r,s;\nL F=e_(mu,nu,r,s)*e_(mu,nu,r,s);\ncontract;", "24"),
    ("L F=f(mu)*g(mu)+f(nu)*g(nu);\nSum mu,nu;", "2*f(N1_?)*g(N1_?)"), ("L F=f(mu);\nSum mu,1,2,3;", "f(1)+f(2)+f(3)"),
    ("#$v=2;\nL F=f(2);\nid f($v?)=1;", "!"), ("L F=`$nothing';", "!"), ("L F=x;\nid x=$nothing;", "!"), ("L F=x;\nid x=y;\nL G=1;", "!"),
    ("L G=(x+y)^3;\nPrint;\n.sort\nDrop G;\nL F=0\n#do j=G\n+f(`j')\n#enddo\n;", None),
]
bad = 0
for program, want in CLAIMS:
    r = run.run(HEAD + program + "\nPrint;\n.end\n")
    if want is None:
        good = r["status"] == "ok"
    elif want == "!":
        good = r["status"] == "error"
    else:
        found = re.findall(r"F=(.*?);", re.sub(r"\s", "", r["stdout"]))
        good = r["status"] == "ok" and found and found[-1] == want
        if not good and found:
            diff = run.run(HEAD + program + f"\n.sort\nDrop;\nL ZZ=F-({want});\nPrint;\n.end\n")
            good = "ZZ=0;" in re.sub(r"\s", "", diff["stdout"])
    bad += not good
    if not good:
        print("BAD", repr(program), "wanted", want, "|", r["status"], " ".join(r["stdout"].split())[-200:])
print(len(CLAIMS), "claims,", bad, "wrong")
