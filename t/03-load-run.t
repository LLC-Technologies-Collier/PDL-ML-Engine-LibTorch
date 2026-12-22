use strict;
use warnings;
use Test::More;
use File::Spec;
use PDL::LiteF;
use PDL::ML::Engine::LibTorch;

# Values, types and dims through load() + run(). Models: t/data/make_models.py
my $class = 'PDL::ML::Engine::LibTorch';
sub model { File::Spec->catfile(qw(t data), "$_[0].pt") }

sub same_ok {
    my ($got, $want, $label) = @_;
    is($got->type . '', $want->type . '', "$label: type");
    is_deeply([$got->dims], [$want->dims], "$label: dims") or return;
    ok(all($got == $want), "$label: values") or diag("got $got\nwant $want");
}

my $x = float(sequence(3, 2) - 2.5);    # not square, so swapped dims would show

my $id = $class->load(model('identity'), device => 'cpu');
is($id->device, 'cpu', 'device is cpu');
same_ok($id->predict($_), $_, 'identity ' . $_->type)
    for $x, $x->double, sequence(long, 3, 2), sequence(longlong, 3, 2);
same_ok($id->predict(sequence(short, 3, 2)), sequence(float, 3, 2),
    'identity short (passed as float)');

my $affine = $class->load(model('affine'), device => 'cpu');
same_ok($affine->predict($x), float($x * 2 + 1), 'affine float');

same_ok($class->load(model('half'), device => 'cpu')->predict($x), $x,
    'float16 output comes back as float');
same_ok($class->load(model('positive'), device => 'cpu')->predict($x),
    byte($x > 0), 'bool output comes back as byte');

done_testing;
